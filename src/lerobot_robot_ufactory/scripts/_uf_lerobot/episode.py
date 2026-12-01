"""Session and episode storage for the lab xArm7 collector."""

import fcntl
import json
import logging
import os
import re
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import UUID, uuid4

import av
import h5py
import numpy as np

from lerobot_robot_ufactory.robots.uf_robot.uf_robot import INIT_SYNC_COMMANDS, INIT_SYNC_JOINT_VELOCITY_RAD

SETUP_ID = "liralab_xarm7_right"
RIGHT_ARM_ID = "arm216"
RIGHT_ARM_IP = "192.168.1.216"
MAX_AGE_NS = 100_000_000
CAMERA_IDS = {
    "035622251296": "external_0",
    "217222067304": "external_1",
    "346222071159": "external_2",
    "346222073068": "external_3",
}
POSE_LABELS = ["x", "y", "z", "qx", "qy", "qz", "qw"]
POSE_UNITS = ["m", "m", "m", "1", "1", "1", "1"]
CONTROL_SOURCE = {"1": "human", "0": "policy"}
ENCODING = {"codec": "h264", "pixel_format": "yuv420p", "crf": 23,
            "preset": "ultrafast", "tune": "zerolatency"}


def utc_string(timestamp):
    return timestamp.isoformat(timespec="microseconds").replace("+00:00", "Z")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def validate_setup_identity(robot_id, robot_ip):
    if (robot_id, robot_ip) != (RIGHT_ARM_ID, RIGHT_ARM_IP):
        raise ValueError(f"Episode format requires the right xArm7 ({RIGHT_ARM_ID} at {RIGHT_ARM_IP}).")


def validate_profile(config):
    robot, teleop = config["robot"], config.get("teleop") or {}
    validate_setup_identity(robot.get("id"), robot.get("robot_ip"))
    controller = {"joint": "uf::gello_teleop", "cartesian": "uf::spacemouse_teleop"}
    if (robot["type"] != "uf::robot"
            or robot.get("robot_dof") != 7 or robot.get("gripper_type") != 1
            or robot.get("no_action")
            or controller.get(robot.get("control_space")) != teleop.get("type")
            or not teleop.get("use_gripper", True)):
        raise ValueError("Episode format requires the right xArm7 GELLO or SpaceMouse profile with the UFACTORY gripper.")
    dataset = config["dataset"]
    numbers = [dataset[name] for name in ("fps", "num_episodes", "episode_time_s")]
    if type(dataset["num_episodes"]) is not int or any(
        type(value) not in (int, float) or not np.isfinite(value) or value <= 0 for value in numbers
    ):
        raise ValueError("The control rate and episode duration must be finite and positive, and the episode count must be a positive integer.")


def valid_transform(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    return (matrix.shape == (4, 4) and np.isfinite(matrix).all()
            and np.allclose(matrix[3], [0, 0, 0, 1])
            and np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5))


def camera_setup(chosen, calibration_id, archive):
    specs = []
    reference_serial = archive.get("reference_serial")
    for camera in chosen:
        serial = camera["serial"]
        calibration = archive["cameras"].get(serial)
        if camera["backend"] != "realsense" or serial not in CAMERA_IDS or not calibration:
            raise ValueError(f"Camera {camera['number']} ({serial}) has no supported 1280×720 RGB calibration. "
                             "Run preflight with cameras from 1,2,3,6.")
        if not valid_transform(calibration["T_reference_from_camera"]):
            raise ValueError(f"Camera {camera['number']} has an invalid archived extrinsic.")
        intrinsics = calibration["factory_intrinsics"]
        if intrinsics["image_size"] != [1280, 720]:
            raise ValueError(f"Camera {camera['number']} calibration does not match the recording dimensions.")
        specs.append({
            "id": CAMERA_IDS[serial], "serial": serial, "fps": camera["fps"],
            "calibration_id": calibration_id, "intrinsics": intrinsics,
            "transform": calibration["T_reference_from_camera"], "reference_serial": reference_serial,
        })
    if not specs:
        raise ValueError("Select at least one calibrated RGB camera.")
    if not reference_serial or reference_serial not in archive["cameras"]:
        raise ValueError("The calibration archive has no valid reference camera serial.")
    return specs


def check_collection_root(root):
    """The shared folder is created once by an administrator, never implicitly by a recorder."""
    if not root.is_dir():
        raise ValueError(f"The collection folder {root} does not exist. "
                         "A lab administrator creates it once; see the setup guide.")
    if not os.access(root, os.W_OK | os.X_OK):
        raise ValueError(f"Your account cannot write to {root}. Ask a lab administrator to add you "
                         "to its group, then log out and back in.")
    if (root / "meta" / "info.json").exists():
        raise ValueError("Choose a shared collection root outside any LeRobot dataset.")


def share_with_group(path, root, mode):
    """Give a new shared file or folder the collection folder's group, so every lab account can use it."""
    try:
        os.chown(path, -1, root.stat().st_gid)
    except PermissionError:
        pass  # Not a member of that group; the folder's setgid bit already set the group.
    os.chmod(path, mode)


@contextmanager
def registry_lock(root):
    lock_path = root / ".registry.lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDONLY, 0o664)
        share_with_group(lock_path, root, 0o664)
    except FileExistsError:
        fd = os.open(lock_path, os.O_RDONLY)  # Read access is enough to lock it.
    with os.fdopen(fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_registry(path, kind):
    if not path.exists():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    entries = document.get(kind + "s") if isinstance(document, dict) else None
    fields = [kind + "_id", "name"] + (["instruction"] if kind == "task" else [])
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip() for key in fields
        ) for entry in entries
    ):
        raise ValueError(f"Invalid {kind} registry: {path}")
    if len({entry[fields[0]] for entry in entries}) != len(entries):
        raise ValueError(f"Duplicate IDs in {path}")
    return entries


def write_registry(path, key, entries):
    temporary = path.with_name(f".{path.name}.{uuid4()}.tmp")
    try:
        write_json(temporary, {key: entries})
        share_with_group(temporary, path.parent, 0o664)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def select_registry_entry(root, kind):
    path = root / (kind + "s.json")
    with registry_lock(root):
        entries = read_registry(path, kind)
        if not path.exists():
            write_registry(path, kind + "s", entries)
    for index, entry in enumerate(entries, 1):
        detail = f" — {entry['instruction']}" if kind == "task" else ""
        print(f"{index}. {entry['name']}{detail}")
    while True:
        choice = input(f"Select a {kind} by number or enter N to add one: ").strip().lower()
        if choice == "n" or not choice and not entries:
            name = input(f"New {kind} name: ").strip()
            instruction = input("Task instructions: ").strip() if kind == "task" else None
            if not name or instruction == "":
                print("Enter a name and, for a task, instructions.")
                continue
            entry = {kind + "_id": f"{kind}_{uuid4()}", "name": name}
            if instruction is not None:
                entry["instruction"] = instruction
            with registry_lock(root):
                current = read_registry(path, kind)
                write_registry(path, kind + "s", [*current, entry])
            return entry
        if choice.isascii() and choice.isdecimal() and len(choice) <= len(str(len(entries))):
            index = int(choice)
            if 1 <= index <= len(entries):
                return entries[index - 1]
        print("Choose a listed number or N.")


def create_session(root):
    root = root.expanduser().resolve()
    check_collection_root(root)
    user = select_registry_entry(root, "user")
    task = select_registry_entry(root, "task")
    start = datetime.now(timezone.utc)
    session_id = f"{SETUP_ID}__{start:%Y%m%dT%H%M%SZ}__{uuid4()}"
    session = {"session_id": session_id, "setup_id": SETUP_ID, "user_id": user["user_id"],
               "user_name": user["name"], "task_id": task["task_id"], "task_name": task["name"],
               "task_instruction": task["instruction"], "started_at_utc": utc_string(start)}
    folder = root / session_id
    folder.mkdir()
    try:
        share_with_group(folder, root, 0o2775)  # Episodes created inside inherit the group.
        (folder / "episodes").mkdir()
        write_json(folder / "session.json", session)
    except BaseException:
        shutil.rmtree(folder)
        raise
    print(f"Recording session: {folder}", flush=True)
    return folder, session


def flush_to_disk(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def pose_to_m_xyzw(pose):
    pose = np.asarray(pose, dtype=np.float64)
    angle = np.linalg.norm(pose[3:])
    # sinc(x) = sin(pi*x)/(pi*x), including the zero-rotation limit.
    xyz = pose[3:] * (0.5 * np.sinc(angle / (2.0 * np.pi)))
    return np.r_[pose[:3] / 1000.0, xyz, np.cos(angle / 2.0)]


def describe_signals(robot, fps):
    joints = [f"joint{i}" for i in range(1, 8)]
    signals = {}
    controls = []
    arm_action = "joint_position" if robot.config.control_space == "joint" else "ee_pose"

    def signal(kind, component, name, labels, units, source, semantics):
        path = f"{kind}/{component}/{name}"
        desc = {
            "hdf5_group": "/" + path, "layout": "aligned_steps", "dtype": "float64",
            "sample_shape": [len(labels)], "robot_id": "robot_0", "component_id": component,
            "labels": labels, "units": units, "source": source, "clock_source_id": "host",
            "timestamp_semantics": semantics,
        }
        if kind == "observation":
            desc.update(selection="latest_available", max_age_ns=MAX_AGE_NS)
        if name == "ee_pose":
            desc.update(reference_frame="robot_base", body_frame="tcp", rotation="quaternion_xyzw",
                        representation_conversion="xArm mm and axis-angle radians to m and xyzw")
        if name == "gripper_position":
            desc.update(open_value=0.0, closed_value=1.0)
        signals[path] = desc
        return path

    signal("observation", "arm", "joint_position", joints, "rad", "measured", "host_receive")
    signal("observation", "arm", "joint_velocity", joints, "rad/s", "measured", "host_receive")
    effort = signal("observation", "arm", "joint_effort", joints, "controller_native", "derived", "host_receive")
    signals[effort].update(
        description="Effort component returned by xArm get_joint_states; stored without conversion.",
        units_status="physical units not specified by the SDK",
    )
    signal("observation", "arm", "ee_pose", POSE_LABELS, POSE_UNITS, "derived", "host_receive_of_source_state")
    signal("observation", "gripper", "gripper_position", ["closedness"], "normalized_closedness",
           "derived", "host_receive_of_source_state")
    signals["observation/gripper/gripper_position"]["representation_conversion"] = (
        "linearly normalized between calibrated native open and closed, then clipped to [0, 1]"
    )
    arm_labels, arm_units = (joints, "rad") if arm_action == "joint_position" else (POSE_LABELS, POSE_UNITS)
    for component, name, labels, units in (
        ("arm", arm_action, arm_labels, arm_units),
        ("gripper", "gripper_position", ["closedness"], "normalized_closedness"),
    ):
        path = signal("action", component, name, labels, units, "commanded", "controller_submission")
        control = {
            "robot_id": "robot_0", "component_id": component, "action_stream": path,
            "representation": name, "mode": "absolute", "units": units,
            "nominal_rate_hz": fps, "command_stage": "submitted_to_controller",
        }
        if name == "joint_position":
            control.update(
                sdk_method="set_servo_angle", joint_order_reference="robots.robot_0.components.arm.joint_names",
                max_speed_rad_s=robot._max_joint_velocity,
                initial_speed_limit_rad_s=min(INIT_SYNC_JOINT_VELOCITY_RAD, robot._max_joint_velocity),
                initial_speed_limited_steps=INIT_SYNC_COMMANDS,
            )
        if name == "ee_pose":
            control.update(sdk_method="set_position_aa", reference_frame="robot_base",
                           body_frame="tcp", rotation="quaternion_xyzw",
                           max_linear_speed_mm_s=robot.config.max_linear_velocity)
        if component == "gripper":
            grip = robot._gripper_param
            control.update(sdk_method="getset_tgpio_modbus_data", open_value=0.0, closed_value=1.0,
                           native_open=grip.open_pos, native_closed=grip.close_pos,
                           native_quantization="clip_to_endpoint_range_then_truncate_to_integer",
                           native_speed=grip.speed)
        controls.append(control)
        annotation = f"annotation/{component}/control_source"
        signals[annotation] = {
            "hdf5_group": "/" + annotation, "layout": "aligned_steps", "dtype": "uint8",
            "sample_shape": [], "robot_id": "robot_0", "component_id": component,
            "labels": ["control_source"], "units": "categorical", "source": "annotation",
            "value_mapping": CONTROL_SOURCE, "aligned_action_stream": path, "clock_source_id": "host",
            "timestamp_semantics": "corresponding_action_submission",
        }
    robot_metadata = {
        "model": "xArm7", "base_frame": "robot_base",
        "components": {
            "arm": {"joint_names": joints, "joint_types": ["revolute"] * 7, "end_effector_frame": "tcp"},
            "gripper": {"type": "UFACTORY xArmGripper", "position_convention": "normalized_closedness",
                        "open_value": 0.0, "closed_value": 1.0},
        },
    }
    robot_metadata["teleoperator"] = "GELLO" if arm_action == "joint_position" else "SpaceMouse"
    if serial := getattr(robot.real_arm, "sn", None):
        robot_metadata["hardware_id"] = str(serial)
    return {"robot_0": robot_metadata}, controls, signals


def xyz_rpy_settings(values, *, is_radian):
    settings = np.asarray(values, dtype=np.float64)
    if settings.shape != (6,) or not np.isfinite(settings).all():
        raise ValueError("Expected six finite xArm Cartesian offset values.")
    rotation = settings[3:] if is_radian else np.deg2rad(settings[3:])
    return {"translation_m": (settings[:3] / 1000).tolist(), "rotation_rpy_rad": rotation.tolist()}


def controller_calibration(arm):
    # The pinned SDK initializes these cached offsets to zero before its
    # report socket receives controller state.
    reporter = getattr(arm, "_arm", None)
    ready = (getattr(reporter, "reported", False) is True
             and getattr(reporter, "_is_first_report", True) is False)
    version = getattr(arm, "version_number", None) if ready else None
    world_supported = isinstance(version, (list, tuple)) and tuple(version) > (1, 2, 11)
    result = {}
    for name in ("tcp_offset", "world_offset"):
        available = ready and (name == "tcp_offset" or world_supported)
        value = getattr(arm, name, None) if available else None
        if (isinstance(value, (tuple, list, np.ndarray)) and np.asarray(value).shape == (6,)
                and np.isfinite(value).all()):
            result[name] = {"source": "xarm_sdk_controller_report", **xyz_rpy_settings(
                value, is_radian=arm.default_is_radian
            )}
        else:
            result[name] = {"status": "unavailable"}
    return result


def describe_setup(robot, teleop):
    cfg, operator = robot.config, teleop.config
    configuration = {
        "id": cfg.id, "target_address": cfg.robot_ip,
        "control_space": cfg.control_space, "joint_count": cfg.robot_dof,
        "gripper_type": cfg.gripper_type, "startup_joint_positions_deg": cfg.start_joints,
        "startup_tcp_pose": (xyz_rpy_settings(cfg.start_tcp_pose[:6], is_radian=False)
                             if cfg.start_tcp_pose and len(cfg.start_tcp_pose) >= 6 else None),
    }
    if cfg.control_space == "joint":
        operator_config = {
            "joint_ids": operator.joint_ids, "joint_signs": operator.joint_signs,
            "leader_start_joint_positions_deg": operator.start_joints,
            "gripper_id": operator.gripper_id, "torque_joint_ids": operator.torque_joint_ids,
            "joint_rebase_rad": teleop._joint_shift.tolist(),
        }
        leader = getattr(teleop.gello_agent, "_robot", None)
        if leader is not None:
            operator_config["leader_joint_zero_offsets_rad"] = leader._joint_offsets[:teleop.dof].tolist()
            if leader.gripper_open_close is not None:
                operator_config["gripper_open_close_rad"] = list(map(float, leader.gripper_open_close))
    else:
        operator_config = {
            "max_input": operator.max_value, "normalized_deadzone": operator.deadzone,
            "max_translation_speed_mm_s": operator.max_pos_speed,
            "max_rotation_speed_deg_s": operator.max_rot_speed,
            "gripper_closedness_per_second": operator.gripper_speed,
            "input_timeout_s": operator.input_timeout_s,
            "input_to_robot_base_axis_mapping": teleop.tx_zup_spnav.tolist(),
        }
    return {"configuration": configuration, "teleoperator_configuration": operator_config,
            "calibration": controller_calibration(robot.real_arm)}


class Episode:
    def __init__(self, folder, session, number, robot, teleop, fps):
        self.session = session
        self.number = number
        self.robot, self.fps = robot, fps
        self.robots, self.controls, self.signals = describe_signals(robot, fps)
        self.robots["robot_0"].update(describe_setup(robot, teleop))
        self.steps = []
        self.final = folder / "episodes" / f"episode_{number:06d}"
        self.temporary = self.final.with_suffix(".tmp")
        self.episode_id = str(uuid4())
        self.command_failures = []
        self.acquisition_error = None
        self.origin_ns = None
        self.keep_temporary = False  # Set when a kept trial could not be saved or moved aside.

    def __enter__(self):
        if self.final.exists():
            raise FileExistsError(self.final)
        self.temporary.mkdir()
        try:
            (self.temporary / "videos").mkdir()
        except BaseException:
            self.temporary.rmdir()
            raise
        return self

    def __exit__(self, *exception):
        if self.temporary.exists() and not self.keep_temporary:
            shutil.rmtree(self.temporary)

    def add_step(self, step_ns, observations, actions, indices, *, interrupted=False):
        values = {**observations, **actions}
        for control in self.controls:
            key = control["action_stream"]
            sample = actions.get(key)
            if (sample is None and not interrupted) or (sample is not None and not sample[2]):
                self.command_failures.append({"step": len(self.steps), "component": control["component_id"]})
        self.steps.append((step_ns, values, indices))

    def _samples(self, key, desc):
        annotation = desc.get("aligned_action_stream")
        for step_ns, samples, _ in self.steps:
            sample = samples.get(annotation or key)
            if sample is not None:
                value, stamp, valid = sample
                relative = stamp - self.origin_ns
                if key.startswith("observation/"):
                    # May be slightly negative: received just before the episode started.
                    valid = valid and 0 <= step_ns - stamp <= MAX_AGE_NS
                if annotation:
                    value = 1
                elif key.endswith("/ee_pose") and np.isfinite(value).all():
                    value = pose_to_m_xyzw(value)
                if valid or not key.startswith("observation/"):
                    yield value, relative, valid
                    continue
            yield np.full(desc["sample_shape"], np.nan) if desc["dtype"] == "float64" else 0, -1, False

    def finalize(self, outcome, camera_results, duration_ns):
        """Write, validate and publish the episode the operator chose to keep."""
        try:
            self._write(outcome, camera_results, duration_ns)
        except BaseException:
            self._keep_failed_save()
            raise

    def _keep_failed_save(self):
        # The operator asked to keep this trial: move it aside rather than delete it.
        if not self.temporary.exists():
            return
        target = self.final.parent.parent / "failed_saves" / f"{self.final.name}-{self.episode_id[:8]}"
        try:
            target.parent.mkdir(exist_ok=True)
            self.temporary.rename(target)
        except OSError:
            # For example a full disk. Leave the files where they are rather than delete them.
            self.keep_temporary = True
            logging.exception("Saving %s failed. Its recorded files were left in %s",
                              self.final.name, self.temporary)
            return
        logging.error("Saving %s failed. Its recorded files were kept in %s", self.final.name, target)

    def _write(self, outcome, camera_results, duration_ns):
        frames = {
            "robot_base": {"description": "xArm controller base frame"},
            "tcp": {"description": "xArm controller-reported tool center point"},
            "camera_rig_reference": {
                "axes": "x_right_y_down_z_forward",
                "description": "Reference camera optical frame from the calibration archive",
                "hardware_id": next(iter(camera_results.values()))["reference_serial"],
            },
        }
        # Streams optional on this controller/firmware are only published if
        # the SDK actually reported them during this recording.
        optional = {"observation/arm/ee_pose", "observation/arm/joint_velocity", "observation/arm/joint_effort"}
        reported = {key for _, samples, _ in self.steps for key in samples}
        signals = {key: desc for key, desc in self.signals.items()
                   if key not in optional or key in reported}
        transforms = []
        if "observation/arm/ee_pose" in signals:
            transforms.append({"parent_frame": "robot_base", "child_frame": "tcp", "type": "dynamic",
                               "pose_stream": "observation/arm/ee_pose"})
        cameras, clocks = {}, {"host": {"mapping": "same_clock"}}
        missing_rgb = {}
        for camera_id, result in camera_results.items():
            descriptor, transform, clock = result["descriptor"], result["transform"], result["clock"]
            if not result["timestamps"]:
                encoding_error = result.get("encoding_error")
                if outcome != "fail":
                    raise ValueError(f"Episode validation failed: {camera_id} recorded no usable RGB frames.")
                rgb = descriptor["modalities"]["rgb"]
                (self.temporary / rgb["file"]).unlink(missing_ok=True)
                missing_rgb[camera_id] = {
                    "hardware_id": descriptor["hardware_id"],
                    "reason": "encoding_failed" if encoding_error is not None else "no_frames_before_stop",
                }
                if encoding_error is not None:
                    missing_rgb[camera_id]["error"] = encoding_error
                logging.warning("Keeping failed episode without RGB for %s: %s.", camera_id,
                                encoding_error or "no frames before stop")
                continue
            cameras[camera_id] = descriptor
            transforms.append(transform)
            frames[transform["child_frame"]] = {"axes": "x_right_y_down_z_forward"}
            if clock:
                clocks[camera_id] = clock
        metadata = {
            "episode_id": self.episode_id, "episode_number": self.number,
            "session_id": self.session["session_id"], "setup_id": self.session["setup_id"],
            "user_id": self.session["user_id"], "user_name": self.session["user_name"],
            "task": {key: self.session["task_" + key] for key in ("id", "name", "instruction")},
            "started_at_utc": utc_string(self.started_at), "duration_ns": duration_ns,
            "num_timesteps": len(self.steps), "outcome": outcome, "collection_mode": "teleoperation",
            "robots": self.robots, "control": self.controls, "signals": signals, "cameras": cameras,
            "timebase": {"unit": "ns", "origin": "episode_start", "clock": "host_monotonic",
                         "step_timestamp_path": "/steps/timestamp_ns",
                         "step_timestamp_semantics": "observation_selection_before_action",
                         "nominal_control_rate_hz": self.fps, "sources": clocks,
                         "negative_timestamps": "observations received shortly before the episode start"},
            "frames": frames, "transforms": transforms,
            "command_failures": self.command_failures,
        }
        if missing_rgb:
            metadata["missing_rgb"] = missing_rgb
        if self.acquisition_error:
            metadata["acquisition_error"] = self.acquisition_error
        with h5py.File(self.temporary / "trajectory.h5", "x") as trajectory:
            trajectory["steps/timestamp_ns"] = np.asarray(
                [stamp - self.origin_ns for stamp, _, _ in self.steps], dtype=np.int64
            )
            for key, desc in signals.items():
                group = trajectory.require_group(key)
                value, timestamp, valid = zip(*self._samples(key, desc), strict=True)
                group["value"] = np.asarray(value, dtype=desc["dtype"])
                group["timestamp_ns"] = np.asarray(timestamp, dtype=np.int64)
                group["valid"] = np.asarray(valid, dtype=np.bool_)
            for camera_id in cameras:
                result = camera_results[camera_id]
                group = trajectory.require_group(f"cameras/{camera_id}/rgb")
                group["timestamp_ns"] = np.asarray(result["timestamps"], dtype=np.int64)
                group["frame_index"] = np.arange(len(result["timestamps"]), dtype=np.int64)
                group["timestamp_source"] = np.asarray(result["timestamp_sources"], dtype=np.uint8)
                trajectory[f"steps/cameras/{camera_id}/rgb/frame_index"] = np.asarray(
                    [indices[camera_id] for _, _, indices in self.steps], dtype=np.int64
                )
        write_json(self.temporary / "metadata.json", metadata)
        validate_episode(self.temporary, self.session)
        # Only a complete episode may ever appear under its final name, even after a power cut.
        for path in [*self.temporary.rglob("*"), self.temporary]:
            flush_to_disk(path)
        if self.final.exists():
            raise FileExistsError(self.final)
        self.temporary.rename(self.final)
        flush_to_disk(self.final.parent)


def require(condition, reason):
    if not condition:
        raise ValueError(f"Episode validation failed: {reason}")


# Units fixed by the shared format, whatever the robot.
SHARED_UNITS = {"ee_pose": POSE_UNITS, "gripper_position": "normalized_closedness"}
# Units this xArm7 setup always writes.
XARM_UNITS = {"joint_position": "rad", "joint_velocity": "rad/s"}


def require_signal_convention(key, desc, setup_id):
    """Check that a stream's labels and units agree with what its name promises."""
    if key.startswith("annotation/"):
        return
    name = key.rsplit("/", 1)[-1]
    labels = desc.get("labels")
    require(isinstance(labels, list) and desc.get("sample_shape") == [len(labels)], f"{key} labels")
    expected = SHARED_UNITS.get(name) or (XARM_UNITS.get(name) if setup_id == SETUP_ID else None)
    require(expected is None or desc.get("units") == expected, f"{key} units")
    if name == "ee_pose":
        require(labels == POSE_LABELS and desc.get("rotation") == "quaternion_xyzw", f"{key} pose convention")
    if name == "gripper_position":
        require(desc.get("open_value") == 0.0 and desc.get("closed_value") == 1.0, f"{key} closedness convention")


def validate_episode(folder, session=None):
    """Check an episode folder against the dataset requirements before it is published."""
    try:
        _validate_episode(folder, session)
    except (KeyError, TypeError, IndexError, FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError(f"Episode validation failed: missing or malformed {exc!r}") from exc


def declared_files(metadata):
    """Every HDF5 dataset and video file the metadata declares, and nothing else."""
    datasets = {"steps/timestamp_ns"}
    for key in metadata["signals"]:
        datasets |= {f"{key}/value", f"{key}/timestamp_ns", f"{key}/valid"}
    videos = set()
    for camera in metadata["cameras"].values():
        rgb = camera["modalities"]["rgb"]
        group = rgb["hdf5_group"].lstrip("/")
        datasets |= {f"{group}/timestamp_ns", f"{group}/frame_index",
                     rgb["timestamp_source_path"].lstrip("/"), rgb["step_frame_index_path"].lstrip("/")}
        videos.add(rgb["file"])
    return datasets, videos


def _validate_episode(folder, session):
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    n, duration = metadata["num_timesteps"], metadata["duration_ns"]
    for field in ("episode_id", "session_id", "setup_id", "user_id", "user_name", "started_at_utc"):
        value = metadata.get(field)
        require(isinstance(value, str) and bool(value.strip()), field)
    try:
        UUID(metadata["episode_id"])
    except ValueError as exc:
        raise ValueError("Episode validation failed: episode_id must be a UUID.") from exc
    try:
        setup, stamp, session_uuid = metadata["session_id"].rsplit("__", 2)
        session_start = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
        session_uuid = UUID(session_uuid)
    except ValueError as exc:
        raise ValueError("Episode validation failed: malformed session_id.") from exc
    require(setup == metadata["setup_id"] and session_uuid.version == 4
            and stamp == session_start.strftime("%Y%m%dT%H%M%SZ"), "session_id and setup identity")
    started_at = metadata["started_at_utc"]
    require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|\+00:00)",
                         started_at), "started_at_utc")
    try:
        datetime.fromisoformat(started_at)
    except ValueError as exc:
        raise ValueError("Episode validation failed: invalid started_at_utc.") from exc
    task = metadata.get("task")
    require(isinstance(task, dict) and all(
        isinstance(task.get(field), str) and task[field].strip() for field in ("id", "name", "instruction")
    ), "task snapshot")
    for field in ("robots", "control", "signals", "timebase"):
        require(bool(metadata.get(field)), field)
    cameras = metadata["cameras"]
    missing_rgb = metadata.get("missing_rgb", {})
    require(isinstance(cameras, dict) and (cameras or missing_rgb), "cameras")
    require(isinstance(missing_rgb, dict) and not cameras.keys() & missing_rgb.keys()
            and (not missing_rgb or metadata["outcome"] == "fail"), "missing RGB views")
    require(folder.name.removesuffix(".tmp") == f"episode_{metadata['episode_number']:06d}", "episode number")
    require(type(n) is int and n > 0 and type(duration) is int and duration > 0
            and metadata["outcome"] in ("success", "fail")
            and metadata["collection_mode"] == "teleoperation", "outcome, mode, or recording length")
    if session:
        for key in ("session_id", "setup_id", "user_id", "user_name"):
            require(metadata[key] == session[key], key)
        require(metadata["task"] == {k: session["task_" + k] for k in ("id", "name", "instruction")}, "task")

    controls = metadata["control"]
    controlled_components = {(control["robot_id"], control["component_id"]) for control in controls}
    require(len(controlled_components) == len(controls), "duplicate controlled component")
    if metadata["setup_id"] == SETUP_ID:
        require(controlled_components == {("robot_0", "arm"), ("robot_0", "gripper")}, "xArm controlled components")
        joint_key = "observation/arm/joint_position"
        joints = metadata["signals"].get(joint_key)
        joint_names = metadata["robots"]["robot_0"]["components"]["arm"]["joint_names"]
        require(joints is not None and joints.get("hdf5_group") == "/" + joint_key
                and joints.get("source") == "measured" and joints.get("units") == "rad"
                and joints.get("sample_shape") == [7] and joints.get("labels") == joint_names,
                "xArm measured joint position")
    require({control["action_stream"] for control in controls}
            == {key for key in metadata["signals"] if key.startswith("action/")}, "declared action streams")

    expected_datasets, expected_videos = declared_files(metadata)
    videos = folder / "videos"
    present_videos = {f"videos/{path.name}" for path in videos.iterdir()} if videos.is_dir() else set()
    require(present_videos == expected_videos, "video files match the registered cameras")
    joint_names = {robot_id: robot["components"].get("arm", {}).get("joint_names")
                   for robot_id, robot in metadata["robots"].items()}

    with h5py.File(folder / "trajectory.h5") as trajectory:
        present = set()
        trajectory.visititems(lambda name, item: present.add(name) if isinstance(item, h5py.Dataset) else None)
        require(present == expected_datasets, "trajectory.h5 holds exactly the declared streams "
                "(no RGB pixels or undeclared data)")
        steps = trajectory["steps/timestamp_ns"][:]
        require(steps.dtype == np.int64 and steps.shape == (n,) and np.all(np.diff(steps) > 0)
                and 0 <= steps[0] <= steps[-1] <= duration, "control step timing")
        for key, desc in metadata["signals"].items():
            require(desc["hdf5_group"] == "/" + key, f"{key} signal path")
            require_signal_convention(key, desc, metadata["setup_id"])
            if desc.get("component_id") == "arm" and key.rsplit("/", 1)[-1].startswith("joint_"):
                require(desc["labels"] == joint_names.get(desc["robot_id"]), f"{key} joint order")
            group = trajectory[desc["hdf5_group"]]
            values, times, valid = (group[field][:] for field in ("value", "timestamp_ns", "valid"))
            require(values.shape == (n, *desc["sample_shape"]) and values.dtype == np.dtype(desc["dtype"])
                    and times.shape == valid.shape == (n,) and times.dtype == np.int64
                    and valid.dtype == np.bool_, f"{key} shape or type")
            # Observations may precede the episode start by up to their freshness limit.
            earliest = -desc["max_age_ns"] if key.startswith("observation/") else 0
            require(np.isfinite(values[valid]).all() and np.all(times[valid] >= earliest)
                    and np.all(times[valid] <= duration), f"{key} sample validity")
            for frame_name in (desc.get("reference_frame"), desc.get("body_frame")):
                require(frame_name is None or frame_name in metadata["frames"], f"{key} reference frame")
            require(desc["clock_source_id"] in metadata["timebase"]["sources"], f"{key} clock source")
            if key.endswith("/gripper_position"):
                bounded = values[valid]
                require(np.all((bounded >= 0) & (bounded <= 1)), f"{key} normalized closedness")
            if key.endswith("/ee_pose"):
                require(np.allclose(np.linalg.norm(values[valid, 3:], axis=1), 1), f"{key} unit quaternion")
            if key.startswith("observation/"):
                ages = (steps - times)[valid]
                require(np.all((0 <= ages) & (ages <= desc["max_age_ns"]))
                        and np.all(np.diff(times[valid]) >= 0), f"{key} observation timing")
            if key.startswith("action/"):
                submitted = times >= 0
                # Each action is submitted within its own step: after it starts, before the next.
                before_next = np.append(steps[1:], duration + 1)
                require(np.all(times[submitted] >= steps[submitted])
                        and np.all(times[submitted] < before_next[submitted])
                        and np.all(np.diff(times[submitted]) > 0), f"{key} submission timing")
            if action_key := desc.get("aligned_action_stream"):
                action = trajectory[action_key]
                require(np.array_equal(times, action["timestamp_ns"][:])
                        and np.array_equal(valid, action["valid"][:])
                        and np.all(values[valid] == 1), f"{key} source alignment")
        for control in controls:
            action_key = control["action_stream"]
            component_id = control["component_id"]
            annotation_key = f"annotation/{component_id}/control_source"
            annotation = metadata["signals"].get(annotation_key)
            require(annotation is not None and annotation.get("aligned_action_stream") == action_key
                    and annotation.get("component_id") == component_id
                    and annotation.get("robot_id") == control["robot_id"]
                    and annotation.get("hdf5_group") == "/" + annotation_key
                    and annotation.get("dtype") == "uint8" and annotation.get("sample_shape") == []
                    and annotation.get("value_mapping") == CONTROL_SOURCE, f"{component_id} control source")
            desc = metadata["signals"][action_key]
            robot = metadata["robots"][control["robot_id"]]
            require(action_key == f"action/{component_id}/{control['representation']}"
                    and component_id in robot["components"] and desc["hdf5_group"] == "/" + action_key
                    and desc["units"] == control["units"] and desc["component_id"] == component_id
                    and desc["robot_id"] == control["robot_id"] and control["mode"] == "absolute",
                    "action description")
            if control["representation"] == "joint_position":
                require(desc["labels"] == robot["components"]["arm"]["joint_names"], "joint order")
        for camera_id, camera in metadata["cameras"].items():
            rgb = camera["modalities"]["rgb"]
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", camera_id), "camera ID")
            group_path = f"/cameras/{camera_id}/rgb"
            require(rgb["hdf5_group"] == group_path
                    and rgb["timestamp_source_path"] == group_path + "/timestamp_source"
                    and rgb["step_frame_index_path"] == f"/steps{group_path}/frame_index", f"{camera_id} frame paths")
            group = trajectory[rgb["hdf5_group"]]
            times, indices = group["timestamp_ns"][:], group["frame_index"][:]
            selected = trajectory[rgb["step_frame_index_path"]][:]
            require(times.ndim == 1 and len(times) > 0 and np.array_equal(indices, np.arange(len(times)))
                    and np.all(np.diff(times) > 0) and 0 <= times[0] <= times[-1] <= duration,
                    f"{camera_id} frame timing")
            source = trajectory[rgb["timestamp_source_path"]][:]
            require(source.shape == times.shape and source.dtype == np.uint8
                    and np.all(source <= 1), f"{camera_id} per-frame timestamp source")
            require(times.dtype == indices.dtype == selected.dtype == np.int64, f"{camera_id} index/timestamp type")
            clock = rgb["clock_source_id"]
            require(clock in metadata["timebase"]["sources"]
                    and (clock != "host" or not np.any(source)), f"{camera_id} clock source")
            require(selected.shape == (n,) and np.all((selected >= -1) & (selected < len(times))),
                    f"{camera_id} indices")
            used = selected >= 0
            age = steps[used] - times[selected[used]]
            require(np.all((age >= 0) & (age <= rgb["max_age_ns"])), f"{camera_id} frame freshness")
            require(rgb["file"] == f"videos/{camera_id}.mp4", f"{camera_id} video path")
            with av.open(str(folder / rgb["file"])) as video:
                stream = video.streams.video[0]
                require(stream.codec_context.name == rgb["encoding"]["codec"]
                        and stream.codec_context.pix_fmt == rgb["encoding"]["pixel_format"],
                        f"{camera_id} codec or pixel format")
                count = 0
                for frame in video.decode(stream):
                    count += 1
                    require((frame.width, frame.height) == (rgb["width"], rgb["height"]),
                            f"{camera_id} dimensions")
                require(count == len(times), f"{camera_id} decoded frame count")
            intrinsics = rgb["intrinsics"]
            matrix = np.asarray(intrinsics["K"])
            require(matrix.shape == (3, 3) and np.isfinite(matrix).all()
                    and np.all(np.diag(matrix) > 0) and rgb["optical_frame"] in metadata["frames"]
                    and camera["parent_frame"] in metadata["frames"], f"{camera_id} calibration")
            require(any(transform["parent_frame"] == camera["parent_frame"]
                        and transform["child_frame"] == rgb["optical_frame"]
                        and transform["type"] == "static" for transform in metadata["transforms"]),
                    f"{camera_id} camera transform")
    for transform in metadata["transforms"]:
        require(transform["parent_frame"] in metadata["frames"]
                and transform["child_frame"] in metadata["frames"], "transform frame reference")
        if transform["type"] == "static":
            require(valid_transform(transform["T_parent_child"]), "static transform")
        else:
            stream = metadata["signals"].get(transform["pose_stream"])
            require(stream is not None and transform["pose_stream"].endswith("/ee_pose")
                    and stream.get("reference_frame") == transform["parent_frame"]
                    and stream.get("body_frame") == transform["child_frame"],
                    "dynamic transform pose stream")
