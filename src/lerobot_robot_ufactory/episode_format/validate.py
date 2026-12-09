"""Check an episode folder against the dataset format, from its own files alone.

Nothing here knows about a particular robot or setup: the same checks apply to
every collector. validate_episode raises ValueError for anything the format
forbids and returns warnings for facts that are allowed but worth reporting.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from uuid import UUID

import av
import h5py
import numpy as np

from .common import (
    COLLECTION_MODES, CONTROL_SOURCE, HUMAN, OPTICAL_AXES, OUTCOMES, POLICY, POSE_LABELS, POSE_UNITS, SAFE_ID,
    read_json, valid_transform,
)

SIGNAL_SOURCES = {"observation": ("measured", "derived"), "action": ("commanded",), "annotation": ("annotation",)}
LAYOUTS = ("aligned_steps", "independent")
SIGNAL_DTYPES = ("float64", "float32", "int64", "int32", "int16", "uint8", "uint16", "bool")
JOINT_UNITS = {"revolute": ("rad", "rad/s"), "prismatic": ("m", "m/s")}
ACTION_MODES = ("absolute", "incremental")
DEPTH_TYPES = ("optical_axis_depth", "radial_range")
LOSSLESS_COMPRESSION = ("gzip", "lzf")
EPISODE_FOLDER = re.compile(r"episode_[0-9]{6,}")
RFC3339_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|\+00:00)")
SESSION_FIELDS = ("session_id", "setup_id", "user_id", "user_name", "task_id", "task_name",
                  "task_instruction", "started_at_utc")


def require(condition, reason):
    if not condition:
        raise ValueError(f"Episode validation failed: {reason}")


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def validate_episode(folder, session=None):
    """Raise ValueError if the episode breaks the format; otherwise return a list of warnings.

    session, when given, is the parent session.json the episode must agree with.
    """
    try:
        return _validate_episode(Path(folder), session)
    except (KeyError, TypeError, IndexError, AttributeError, FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError(f"Episode validation failed: missing or malformed {exc!r}") from exc


def check_utc_time(value, field):
    require(isinstance(value, str) and RFC3339_UTC.fullmatch(value), field)
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Episode validation failed: invalid {field}.") from exc


def check_session_id(session_id, setup_id):
    try:
        setup, stamp, session_uuid = session_id.rsplit("__", 2)
        session_start = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
        session_uuid = UUID(session_uuid)
    except ValueError as exc:
        raise ValueError("Episode validation failed: malformed session_id.") from exc
    require(setup == setup_id and SAFE_ID.fullmatch(setup_id) and session_uuid.version == 4
            and stamp == session_start.strftime("%Y%m%dT%H%M%SZ"), "session_id and setup identity")


def validate_session_metadata(session, folder=None):
    """session.json: the selected user, task and setup, and the folder it names."""
    require(isinstance(session, dict), "session.json must be an object")
    for field in SESSION_FIELDS:
        require(nonempty_string(session.get(field)), f"session.json {field}")
    check_session_id(session["session_id"], session["setup_id"])
    check_utc_time(session["started_at_utc"], "session started_at_utc")
    if folder is not None:
        require(Path(folder).name == session["session_id"], "session folder name matches session_id")


def _validate_episode(folder, session):
    metadata = read_json(folder / "metadata.json")
    require(isinstance(metadata, dict), "metadata.json must be an object")
    check_identity(metadata, folder, session)
    frames = metadata["frames"]
    require(isinstance(frames, dict), "frames")
    components = check_robots(metadata["robots"], frames)
    sources = check_timebase(metadata["timebase"])
    signals, cameras, controls = metadata["signals"], metadata["cameras"], metadata["control"]
    require(isinstance(signals, dict) and signals, "signals")
    require(isinstance(controls, list) and controls, "control")
    require(isinstance(cameras, dict), "cameras")
    require(isinstance(metadata["transforms"], list), "transforms")
    missing_rgb = metadata.get("missing_rgb", {})
    require(isinstance(missing_rgb, dict) and not cameras.keys() & missing_rgb.keys()
            and (not missing_rgb or metadata["outcome"] == "fail"), "missing RGB views")

    expected_datasets, expected_videos = declared_files(metadata)
    videos = folder / "videos"
    present_videos = {f"videos/{path.name}" for path in videos.iterdir()} if videos.is_dir() else set()
    require(present_videos == expected_videos, "video files match the registered cameras")

    n, duration = metadata["num_timesteps"], metadata["duration_ns"]
    warnings = []
    with h5py.File(folder / "trajectory.h5", "r") as trajectory:
        present = set()
        trajectory.visititems(lambda name, item: present.add(name) if isinstance(item, h5py.Dataset) else None)
        require(present == expected_datasets, "trajectory.h5 holds exactly the declared streams "
                "(no RGB pixels or undeclared data)")
        steps = trajectory["steps/timestamp_ns"][:]
        require(steps.dtype == np.int64 and steps.shape == (n,) and np.all(np.diff(steps) > 0)
                and 0 <= steps[0] <= steps[-1] <= duration, "control step timing")
        for key, desc in signals.items():
            check_signal(key, desc, trajectory, metadata, components, sources, steps)
        check_controls(metadata, components, trajectory)
        for camera_id, camera in cameras.items():
            warnings += check_camera(camera_id, camera, trajectory, metadata, sources, steps)
    warnings += check_transforms(metadata)
    for camera_id, missing in missing_rgb.items():
        warnings.append(f"{camera_id}: no RGB saved ({missing.get('reason', 'unknown reason')})")
    if metadata.get("command_failures"):
        warnings.append(f"{len(metadata['command_failures'])} command(s) were not accepted by the controller")
    if metadata.get("acquisition_error"):
        warnings.append(f"recording stopped by an error: {metadata['acquisition_error'].get('message')}")
    return warnings


def check_identity(metadata, folder, session):
    for field in ("episode_id", "session_id", "setup_id", "user_id", "user_name", "started_at_utc"):
        require(nonempty_string(metadata.get(field)), field)
    try:
        UUID(metadata["episode_id"])
    except ValueError as exc:
        raise ValueError("Episode validation failed: episode_id must be a UUID.") from exc
    check_session_id(metadata["session_id"], metadata["setup_id"])
    check_utc_time(metadata["started_at_utc"], "started_at_utc")
    task = metadata.get("task")
    require(isinstance(task, dict) and all(nonempty_string(task.get(field)) for field in ("id", "name", "instruction")),
            "task snapshot")
    number = metadata["episode_number"]
    require(type(number) is int and number >= 0
            and folder.name.removesuffix(".tmp") == f"episode_{number:06d}", "episode number")
    n, duration = metadata["num_timesteps"], metadata["duration_ns"]
    require(type(n) is int and n > 0 and type(duration) is int and duration > 0, "recording length")
    require(metadata["outcome"] in OUTCOMES, "outcome")
    require(metadata["collection_mode"] in COLLECTION_MODES, "collection_mode")
    if session:
        for key in ("session_id", "setup_id", "user_id", "user_name"):
            require(metadata[key] == session[key], key)
        require(task == {k: session["task_" + k] for k in ("id", "name", "instruction")}, "task")


def check_robots(robots, frames):
    """Returns component_id -> (robot_id, component description). Component IDs are unique per episode."""
    require(isinstance(robots, dict) and robots, "robots")
    components = {}
    for robot_id, robot in robots.items():
        require(SAFE_ID.fullmatch(robot_id) and robot.get("base_frame") in frames, f"{robot_id} base frame")
        parts = robot.get("components")
        require(isinstance(parts, dict) and parts, f"{robot_id} components")
        for component_id, component in parts.items():
            require(SAFE_ID.fullmatch(component_id) and component_id not in components,
                    f"component ID {component_id} must be unique within the episode")
            if "joint_names" in component:
                names, types = component["joint_names"], component.get("joint_types")
                require(isinstance(names, list) and names and all(nonempty_string(name) for name in names)
                        and len(set(names)) == len(names), f"{component_id} joint names")
                require(isinstance(types, list) and len(types) == len(names)
                        and all(kind in JOINT_UNITS for kind in types), f"{component_id} joint types")
            if "end_effector_frame" in component:
                require(component["end_effector_frame"] in frames, f"{component_id} end-effector frame")
            if component.get("position_convention") == "normalized_closedness":
                require(component.get("open_value") == 0.0 and component.get("closed_value") == 1.0,
                        f"{component_id} closedness convention")
            components[component_id] = (robot_id, component)
    return components


def check_timebase(timebase):
    require(isinstance(timebase, dict) and timebase.get("unit") == "ns" and timebase.get("origin") == "episode_start"
            and timebase.get("step_timestamp_path") == "/steps/timestamp_ns"
            and nonempty_string(timebase.get("clock")), "timebase")
    sources = timebase.get("sources")
    require(isinstance(sources, dict) and sources and all(
        isinstance(source, dict) and nonempty_string(source.get("mapping")) for source in sources.values()
    ), "timebase clock sources and their mappings")
    return sources


def declared_files(metadata):
    """Every HDF5 dataset and video file the metadata declares, and nothing else."""
    datasets = {"steps/timestamp_ns"}
    for desc in metadata["signals"].values():
        group = desc["hdf5_group"].lstrip("/")
        datasets |= {f"{group}/value", f"{group}/timestamp_ns", f"{group}/valid"}
    videos = set()
    for camera in metadata["cameras"].values():
        for modality, desc in camera["modalities"].items():
            group = desc["hdf5_group"].lstrip("/")
            if modality == "rgb":
                datasets |= {f"{group}/timestamp_ns", f"{group}/frame_index"}
                videos.add(desc["file"])
            else:
                datasets |= {f"{group}/value", f"{group}/timestamp_ns", f"{group}/valid"}
            # Every other declared *_path names one more dataset, such as the step references.
            datasets |= {value.lstrip("/") for name, value in desc.items()
                         if name.endswith("_path") and isinstance(value, str) and value.startswith("/")}
    return datasets, videos


def resolve_reference(metadata, reference):
    value = metadata
    for part in reference.split("."):
        value = value[part]
    return value


def check_signal(key, desc, trajectory, metadata, components, sources, steps):
    parts = key.split("/")
    require(len(parts) == 3 and parts[0] in SIGNAL_SOURCES, f"{key} signal name")
    kind, component_id, name = parts
    require(isinstance(desc, dict) and desc.get("hdf5_group") == "/" + key, f"{key} signal path")
    require(desc.get("layout") in LAYOUTS, f"{key} layout")
    require(desc.get("source") in SIGNAL_SOURCES[kind], f"{key} source")
    robot_id, component = components.get(component_id, (None, None))
    require(component is not None and desc.get("component_id") == component_id
            and desc.get("robot_id") == robot_id, f"{key} robot component")
    require(desc.get("clock_source_id") in sources, f"{key} clock source")
    require(nonempty_string(desc.get("timestamp_semantics")), f"{key} timestamp semantics")
    shape = desc.get("sample_shape")
    require(isinstance(shape, list) and all(type(size) is int and size > 0 for size in shape), f"{key} sample shape")
    require(desc.get("dtype") in SIGNAL_DTYPES, f"{key} dtype")
    aligned = desc["layout"] == "aligned_steps"
    require(kind == "observation" or aligned, f"{key}: actions and annotations are aligned to control steps")
    if kind != "annotation":
        check_signal_convention(key, name, desc, component, metadata["frames"])

    n, duration = metadata["num_timesteps"], metadata["duration_ns"]
    group = trajectory[desc["hdf5_group"]]
    values, times, valid = (group[field][:] for field in ("value", "timestamp_ns", "valid"))
    rows = n if aligned else len(times)
    require(values.shape == (rows, *shape) and values.dtype == np.dtype(desc["dtype"])
            and times.shape == valid.shape == (rows,) and times.dtype == np.int64
            and valid.dtype == np.bool_, f"{key} shape or type")
    if values.dtype.kind == "f":
        require(np.isfinite(values[valid]).all(), f"{key} sample validity")
    if kind == "observation":
        # Observations may precede the episode start, by at most their freshness limit when aligned.
        max_age = desc.get("max_age_ns")
        if aligned:
            require(type(max_age) is int and max_age > 0 and nonempty_string(desc.get("selection")),
                    f"{key} observation selection rule and freshness limit")
        earliest = -max_age if type(max_age) is int else 0
        require(np.all(times[valid] >= earliest) and np.all(times[valid] <= duration), f"{key} sample validity")
        require(np.all(np.diff(times[valid]) >= 0), f"{key} observation timing")
        if aligned:
            ages = (steps - times)[valid]
            require(np.all((0 <= ages) & (ages <= max_age)), f"{key} observation timing")
    if kind == "action":
        submitted = times >= 0
        # Each action is submitted within its own step: after it starts, before the next.
        before_next = np.append(steps[1:], duration + 1)
        require(np.all(times[~submitted] == -1) and not np.any(valid & ~submitted)
                and np.all(times[submitted] >= steps[submitted])
                and np.all(times[submitted] < before_next[submitted])
                and np.all(np.diff(times[submitted]) > 0), f"{key} submission timing")
    if name == "gripper_position" and desc.get("units") == "normalized_closedness":
        bounded = values[valid]
        require(np.all((bounded >= 0) & (bounded <= 1)), f"{key} normalized closedness")
    if name == "gripper_position" and desc.get("units") == "m":
        require(np.all(values[valid] >= 0), f"{key} opening in metres")
    if name == "ee_pose":
        require(np.allclose(np.linalg.norm(values[valid, 3:], axis=1), 1), f"{key} unit quaternion")


def check_signal_convention(key, name, desc, component, frames):
    """Labels and units must agree with what the stream's name promises, whatever the robot."""
    labels, shape, units = desc.get("labels"), desc["sample_shape"], desc.get("units")
    if len(shape) == 1:
        require(isinstance(labels, list) and shape == [len(labels)]
                and all(isinstance(label, str) for label in labels), f"{key} labels")
        require(nonempty_string(units) or (isinstance(units, list) and len(units) == len(labels)), f"{key} units")
    for frame_name in (desc.get("reference_frame"), desc.get("body_frame")):
        require(frame_name is None or frame_name in frames, f"{key} reference frame")
    joint_names = component.get("joint_names")
    if name in ("joint_position", "joint_velocity", "joint_effort"):
        require(joint_names is not None and labels == joint_names, f"{key} joint order")
    if name in ("joint_position", "joint_velocity"):
        column = 0 if name == "joint_position" else 1
        expected = [JOINT_UNITS[kind][column] for kind in component["joint_types"]]
        actual = units if isinstance(units, list) else [units] * len(expected)
        require(actual == expected, f"{key} units")
    if name == "ee_pose":
        require(labels == POSE_LABELS and units == POSE_UNITS and desc.get("rotation") == "quaternion_xyzw",
                f"{key} pose convention")
        require(desc.get("reference_frame") in frames and desc.get("body_frame") in frames, f"{key} reference frame")
    if name == "gripper_position":
        require(units in ("normalized_closedness", "m"), f"{key} units")
        if units == "normalized_closedness":
            require(desc.get("open_value") == 0.0 and desc.get("closed_value") == 1.0, f"{key} closedness convention")


def check_controls(metadata, components, trajectory):
    signals, mode = metadata["signals"], metadata["collection_mode"]
    controlled = set()
    for control in metadata["control"]:
        component_id, robot_id = control.get("component_id"), control.get("robot_id")
        require(components.get(component_id, (None,))[0] == robot_id, f"control component {component_id}")
        require(component_id not in controlled, "duplicate controlled component")
        controlled.add(component_id)
        action_key = control.get("action_stream")
        desc = signals.get(action_key)
        require(desc is not None and action_key == f"action/{component_id}/{control.get('representation')}"
                and desc["units"] == control.get("units") and desc["robot_id"] == robot_id
                and desc["component_id"] == component_id and control.get("mode") in ACTION_MODES
                and nonempty_string(control.get("command_stage")), "action description")
        if control["mode"] == "incremental":
            require(nonempty_string(control.get("composition")),
                    "action description: incremental actions must declare their composition convention")
        component = components[component_id][1]
        if control["representation"] == "joint_position":
            reference = control.get("joint_order_reference")
            require(isinstance(reference, str) and resolve_reference(metadata, reference) == desc["labels"]
                    == component.get("joint_names"), "joint order")
        if component.get("joint_names"):
            joints = signals.get(f"observation/{component_id}/joint_position")
            require(joints is not None and joints.get("source") == "measured",
                    f"{component_id} measured joint position")

        annotation_key = f"annotation/{component_id}/control_source"
        annotation = signals.get(annotation_key)
        require(annotation is not None and annotation.get("aligned_action_stream") == action_key
                and annotation.get("dtype") == "uint8" and annotation.get("sample_shape") == []
                and annotation.get("value_mapping") == CONTROL_SOURCE, f"{component_id} control source")
        source, action = trajectory[annotation_key], trajectory[action_key]
        times, valid = source["timestamp_ns"][:], source["valid"][:]
        require(np.array_equal(times, action["timestamp_ns"][:]) and np.array_equal(valid, action["valid"][:]),
                f"{annotation_key} source alignment")
        labels = source["value"][:][valid]
        allowed = {"teleoperation": {HUMAN}, "policy": {POLICY}, "interactive": {HUMAN, POLICY}}[mode]
        require(set(labels.tolist()) <= allowed, f"{annotation_key} values agree with collection_mode {mode}")
    require({control["action_stream"] for control in metadata["control"]}
            == {key for key in signals if key.startswith("action/")}, "declared action streams")
    require(all(key.split("/")[1] in controlled for key in signals
                if key.startswith("annotation/") and key.endswith("/control_source")),
            "control source without a control")


def check_camera(camera_id, camera, trajectory, metadata, sources, steps):
    frames, duration, n = metadata["frames"], metadata["duration_ns"], metadata["num_timesteps"]
    require(SAFE_ID.fullmatch(camera_id), "camera ID")
    require(nonempty_string(camera.get("role")), f"{camera_id} role")
    modalities = camera["modalities"]
    require(isinstance(modalities, dict) and modalities and set(modalities) <= {"rgb", "depth"},
            f"{camera_id} modalities")
    require(camera.get("parent_frame") in frames, f"{camera_id} calibration")
    warnings = []
    for modality, desc in modalities.items():
        group_path = f"/cameras/{camera_id}/{modality}"
        require(desc["hdf5_group"] == group_path and desc["step_frame_index_path"] == f"/steps{group_path}/frame_index",
                f"{camera_id} frame paths")
        optical = desc.get("optical_frame")
        require(optical in frames and camera["parent_frame"] in frames, f"{camera_id} calibration")
        require(frames[optical].get("axes") == OPTICAL_AXES, f"{camera_id} optical frame axes")
        require(any(transform["parent_frame"] == camera["parent_frame"] and transform["child_frame"] == optical
                    and transform["type"] == "static" for transform in metadata["transforms"]),
                f"{camera_id} camera transform")
        width, height = desc.get("width"), desc.get("height")
        intrinsics = desc["intrinsics"]
        matrix = np.asarray(intrinsics["K"], dtype=np.float64)
        coefficients = intrinsics["distortion_coefficients"]
        require(type(width) is int and type(height) is int and width > 0 and height > 0
                and matrix.shape == (3, 3) and np.isfinite(matrix).all() and np.all(np.diag(matrix) > 0)
                and nonempty_string(intrinsics.get("distortion_model")) and isinstance(coefficients, list)
                and np.isfinite(np.asarray(coefficients, dtype=np.float64)).all(), f"{camera_id} calibration")
        clock = desc.get("clock_source_id")
        require(clock in sources and nonempty_string(desc.get("timestamp_semantics")), f"{camera_id} clock source")
        group = trajectory[group_path]
        times = group["timestamp_ns"][:]
        selected = trajectory[desc["step_frame_index_path"]][:]
        if modality == "rgb":
            count = check_rgb(camera_id, desc, group, trajectory, sources, duration)
        else:
            count = check_depth(camera_id, desc, group, width, height, duration)
        require(selected.dtype == np.int64 and selected.shape == (n,)
                and np.all((selected >= -1) & (selected < count)), f"{camera_id} indices")
        max_age = desc.get("max_age_ns")
        require(type(max_age) is int and max_age > 0 and nonempty_string(desc.get("frame_selection")),
                f"{camera_id} frame selection rule")
        used = selected >= 0
        age = steps[used] - times[selected[used]]
        require(np.all((age >= 0) & (age <= max_age)), f"{camera_id} frame freshness")
        dropped = camera.get("dropped_frames")
        if isinstance(dropped, dict) and any(dropped.values()):
            warnings.append(f"{camera_id}: dropped or rejected frames {dropped}")
    return warnings


def check_rgb(camera_id, rgb, group, trajectory, sources, duration):
    times, indices = group["timestamp_ns"][:], group["frame_index"][:]
    require(times.ndim == 1 and len(times) > 0 and np.array_equal(indices, np.arange(len(times)))
            and np.all(np.diff(times) > 0) and 0 <= times[0] <= times[-1] <= duration,
            f"{camera_id} frame timing")
    require(times.dtype == indices.dtype == np.int64, f"{camera_id} index/timestamp type")
    require(rgb.get("decoded_color_order") == "rgb" and type(rgb.get("nominal_rate_hz")) in (int, float)
            and rgb["nominal_rate_hz"] > 0, f"{camera_id} color order and nominal rate")
    encoding = rgb.get("encoding")
    require(isinstance(encoding, dict) and nonempty_string(encoding.get("codec"))
            and nonempty_string(encoding.get("pixel_format")), f"{camera_id} encoding settings")
    group_path = rgb["hdf5_group"]
    for name, path in rgb.items():
        if name.endswith("_path") and name != "step_frame_index_path":
            require(isinstance(path, str) and path.startswith(group_path + "/")
                    and trajectory[path].shape[:1] == times.shape, f"{camera_id} per-frame arrays")
    # Optional per-frame record of which clock each timestamp came from.
    if "timestamp_source_path" in rgb:
        source = trajectory[rgb["timestamp_source_path"]][:]
        values = rgb["timestamp_source_values"]
        allowed = {rgb["clock_source_id"], rgb.get("fallback_clock_source_id")} - {None}
        require(source.shape == times.shape and source.dtype.kind in "ui"
                and {str(value) for value in np.unique(source)} <= set(values),
                f"{camera_id} per-frame timestamp source")
        used = {values[str(value)]["clock_source_id"] for value in np.unique(source)}
        require(used <= allowed and used <= set(sources), f"{camera_id} clock source")
    require(rgb["file"] == f"videos/{camera_id}.mp4", f"{camera_id} video path")
    folder = Path(group.file.filename).parent
    with av.open(str(folder / rgb["file"])) as video:
        stream = video.streams.video[0]
        require(stream.codec_context.name == encoding["codec"]
                and stream.codec_context.pix_fmt == encoding["pixel_format"],
                f"{camera_id} codec or pixel format")
        count = 0
        for frame in video.decode(stream):
            count += 1
            require((frame.width, frame.height) == (rgb["width"], rgb["height"]), f"{camera_id} dimensions")
    require(count == len(times), f"{camera_id} decoded frame count")
    return count


def check_depth(camera_id, depth, group, width, height, duration):
    values = group["value"]
    times, valid = group["timestamp_ns"][:], group["valid"][:]
    require(values.ndim == 3 and values.shape[1:] == (height, width)
            and values.dtype in (np.dtype("uint16"), np.dtype("float32")), f"{camera_id} depth shape or type")
    if values.dtype == np.dtype("uint16"):
        scale = depth.get("depth_scale_m_per_unit")
        require(type(scale) in (int, float) and scale > 0, f"{camera_id} depth scale")
    else:
        require(depth.get("units") == "m", f"{camera_id} depth units")
    require(values.compression in LOSSLESS_COMPRESSION, f"{camera_id} depth lossless compression")
    valid_range = depth.get("valid_range_m")
    require(depth.get("depth_type") in DEPTH_TYPES and isinstance(depth.get("registered_to_rgb"), bool)
            and "invalid_value" in depth and isinstance(valid_range, list) and len(valid_range) == 2,
            f"{camera_id} depth description")
    require(times.dtype == np.int64 and times.shape == valid.shape == (values.shape[0],)
            and valid.dtype == np.bool_ and np.all(np.diff(times) > 0)
            and (len(times) == 0 or 0 <= times[0] <= times[-1] <= duration), f"{camera_id} depth timing")
    return values.shape[0]


def check_transforms(metadata):
    frames, signals = metadata["frames"], metadata["signals"]
    for transform in metadata["transforms"]:
        require(transform["parent_frame"] in frames and transform["child_frame"] in frames,
                "transform frame reference")
        if transform["type"] == "static":
            require(valid_transform(transform["T_parent_child"]), "static transform")
        else:
            require(transform["type"] == "dynamic", "transform type")
            stream = signals.get(transform["pose_stream"])
            require(stream is not None and transform["pose_stream"].endswith("/ee_pose")
                    and stream.get("reference_frame") == transform["parent_frame"]
                    and stream.get("body_frame") == transform["child_frame"],
                    "dynamic transform pose stream")
    unresolved = metadata.get("unresolved_transforms", [])
    require(isinstance(unresolved, list) and all(
        isinstance(gap, dict) and gap.get("parent_frame") in frames and gap.get("child_frame") in frames
        and nonempty_string(gap.get("reason")) for gap in unresolved
    ), "unresolved transforms")
    # Every frame must be reachable from every other one, so that camera pixels can be
    # related to the robot. A link without calibration must be declared, not left out.
    parent = {name: name for name in frames}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for link in [*metadata["transforms"], *unresolved]:
        parent[root(link["parent_frame"])] = root(link["child_frame"])
    groups = {root(name) for name in frames}
    require(len(groups) <= 1, "frame graph: every frame must connect to the robot base frames through "
            "transforms, or through a declared unresolved transform")
    return [f"no calibrated transform from {gap['parent_frame']} to {gap['child_frame']}: {gap['reason']}"
            for gap in unresolved]
