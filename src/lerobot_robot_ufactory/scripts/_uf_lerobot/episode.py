"""xArm adapter for the lab dataset format: what the xArm streams mean and how they are stored.

Storage, naming and validation come from lerobot_robot_ufactory.episode_format and
are the same for every setup. This module only describes xArm arms (one or two),
their UFACTORY grippers, GELLO or SpaceMouse teleoperation and the bench cameras.
"""

import logging
from dataclasses import dataclass

import numpy as np

from lerobot_robot_ufactory.episode_format.collection import (  # noqa: F401  (re-exported for callers)
    check_collection_root, create_session, remove_if_empty,
)
from lerobot_robot_ufactory.episode_format.common import (
    CONTROL_SOURCE, HUMAN, OPTICAL_AXES, POLICY, POSE_LABELS, POSE_UNITS, utc_string, valid_transform,
)
from lerobot_robot_ufactory.episode_format.validate import validate_episode  # noqa: F401
from lerobot_robot_ufactory.episode_format.writer import EpisodeFolder
from lerobot_robot_ufactory.robots.uf_robot.uf_robot import INIT_SYNC_COMMANDS, INIT_SYNC_JOINT_VELOCITY_RAD

from .setup_config import check_matches_profile, world_offset_matches

MAX_AGE_NS = 100_000_000
CAMERA_RIG_FRAME = "camera_rig_reference"
JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
ENCODING = {"codec": "h264", "pixel_format": "yuv420p", "crf": 23,
            "preset": "ultrafast", "tune": "zerolatency"}
CONTROLLERS = {"joint": "uf::gello_teleop", "cartesian": "uf::spacemouse_teleop"}


def validate_profile(config, setup):
    """Only xArm7 arms with the UFACTORY gripper, driven by GELLO or SpaceMouse, record this format."""
    robot, teleop = config["robot"], config.get("teleop") or {}
    check_matches_profile(setup, robot)
    if robot.get("type") == "uf::multiple_robot":
        children, leaders = robot.get("robots") or {}, teleop.get("teleops") or {}
        if (teleop.get("type") != "uf::multiple_gello_teleop" or set(children) != set(leaders)
                or robot.get("async_action")):
            raise ValueError("A two-arm episode profile needs uf::multiple_gello_teleop with one GELLO "
                             "per arm, and async_action: false.")
        pairs = [(children[key], leaders[key]) for key in children]
    else:
        pairs = [(robot, teleop)]
    for arm, operator in pairs:
        if (arm.get("type") != "uf::robot" or arm.get("robot_dof") != 7 or arm.get("gripper_type") != 1
                or arm.get("no_action") or CONTROLLERS.get(arm.get("control_space")) != operator.get("type")
                or not operator.get("use_gripper", True)):
            raise ValueError("Episode format requires xArm7 arms with the UFACTORY gripper, "
                             "driven by GELLO (joint control) or SpaceMouse (Cartesian control).")
    dataset = config["dataset"]
    numbers = [dataset[name] for name in ("fps", "num_episodes", "episode_time_s")]
    if type(dataset["num_episodes"]) is not int or any(
        type(value) not in (int, float) or not np.isfinite(value) or value <= 0 for value in numbers
    ):
        raise ValueError("The control rate and episode duration must be finite and positive, and the episode count must be a positive integer.")


def camera_setup(chosen, calibration_id, archive, setup):
    """Recording specs for the chosen cameras, named by the setup and calibrated by the archive."""
    names = {str(camera["serial"]): (camera_id, camera["role"]) for camera_id, camera in setup["cameras"].items()}
    specs = []
    reference_serial = archive.get("reference_serial")
    for camera in chosen:
        serial = camera["serial"]
        calibration = archive["cameras"].get(serial)
        if camera["backend"] != "realsense" or serial not in names or not calibration:
            raise ValueError(f"Camera {camera['number']} ({serial}) has no supported 1280×720 RGB calibration "
                             f"in setup {setup['setup_id']}. Run preflight with cameras from 1,2,3,6.")
        if not valid_transform(calibration["T_reference_from_camera"]):
            raise ValueError(f"Camera {camera['number']} has an invalid archived extrinsic.")
        intrinsics = calibration["factory_intrinsics"]
        if intrinsics["image_size"] != [1280, 720]:
            raise ValueError(f"Camera {camera['number']} calibration does not match the recording dimensions.")
        camera_id, role = names[serial]
        specs.append({
            "id": camera_id, "role": role, "serial": serial, "fps": camera["fps"],
            "calibration_id": calibration_id, "intrinsics": intrinsics,
            "transform": calibration["T_reference_from_camera"], "reference_serial": reference_serial,
        })
    if not specs:
        raise ValueError("Select at least one calibrated RGB camera.")
    if not reference_serial or reference_serial not in archive["cameras"]:
        raise ValueError("The calibration archive has no valid reference camera serial.")
    return specs


@dataclass
class Arm:
    """One xArm of the setup, with its teleoperator and its setup-file entry."""
    robot_id: str
    robot: object
    teleop: object
    setup: dict
    robot_camera: dict

    @property
    def arm(self):
        return self.setup["components"]["arm"]

    @property
    def gripper(self):
        return self.setup["components"]["gripper"]


def bind_arms(robot, teleop, setup, robot_camera):
    """Pair each arm of the setup with its robot and teleoperator objects, and name its streams."""
    arms = []
    for robot_id, entry in setup["robots"].items():
        key = setup["profile_keys"][robot_id]
        arm_robot = robot.robots[key] if key else robot
        arm_teleop = teleop.teleops[key] if key else teleop
        arm_robot.episode_components = dict(entry["components"])
        arms.append(Arm(robot_id, arm_robot, arm_teleop, entry, robot_camera[robot_id]))
    return arms


def pose_to_m_xyzw(pose):
    pose = np.asarray(pose, dtype=np.float64)
    angle = np.linalg.norm(pose[3:])
    # sinc(x) = sin(pi*x)/(pi*x), including the zero-rotation limit.
    xyz = pose[3:] * (0.5 * np.sinc(angle / (2.0 * np.pi)))
    return np.r_[pose[:3] / 1000.0, xyz, np.cos(angle / 2.0)]


def describe_signals(arm, fps):
    """Signals, control entries and robot description for one arm."""
    robot, robot_id = arm.robot, arm.robot_id
    base, tcp = arm.setup["base_frame"], arm.setup["tcp_frame"]
    signals = {}
    controls = []
    arm_action = "joint_position" if robot.config.control_space == "joint" else "ee_pose"

    def signal(kind, component, name, labels, units, source, semantics):
        path = f"{kind}/{component}/{name}"
        desc = {
            "hdf5_group": "/" + path, "layout": "aligned_steps", "dtype": "float64",
            "sample_shape": [len(labels)], "robot_id": robot_id, "component_id": component,
            "labels": labels, "units": units, "source": source, "clock_source_id": "host",
            "timestamp_semantics": semantics,
        }
        if kind == "observation":
            desc.update(selection="latest_available", max_age_ns=MAX_AGE_NS)
        if name == "ee_pose":
            desc.update(reference_frame=base, body_frame=tcp, rotation="quaternion_xyzw",
                        representation_conversion="xArm mm and axis-angle radians to m and xyzw")
        if name == "gripper_position":
            desc.update(open_value=0.0, closed_value=1.0)
        signals[path] = desc
        return path

    signal("observation", arm.arm, "joint_position", JOINT_NAMES, "rad", "measured", "host_receive")
    signal("observation", arm.arm, "joint_velocity", JOINT_NAMES, "rad/s", "measured", "host_receive")
    effort = signal("observation", arm.arm, "joint_effort", JOINT_NAMES, "controller_native", "derived", "host_receive")
    signals[effort].update(
        description="Effort component returned by xArm get_joint_states; stored without conversion.",
        units_status="physical units not specified by the SDK",
    )
    signal("observation", arm.arm, "ee_pose", POSE_LABELS, POSE_UNITS, "derived", "host_receive_of_source_state")
    gripper_observation = signal("observation", arm.gripper, "gripper_position", ["closedness"],
                                 "normalized_closedness", "derived", "host_receive_of_source_state")
    signals[gripper_observation]["representation_conversion"] = (
        "linearly normalized between calibrated native open and closed, then clipped to [0, 1]"
    )
    arm_labels, arm_units = (JOINT_NAMES, "rad") if arm_action == "joint_position" else (POSE_LABELS, POSE_UNITS)
    for component, name, labels, units in (
        (arm.arm, arm_action, arm_labels, arm_units),
        (arm.gripper, "gripper_position", ["closedness"], "normalized_closedness"),
    ):
        path = signal("action", component, name, labels, units, "commanded", "controller_submission")
        control = {
            "robot_id": robot_id, "component_id": component, "action_stream": path,
            "representation": name, "mode": "absolute", "units": units,
            "nominal_rate_hz": fps, "command_stage": "submitted_to_controller",
        }
        if name == "joint_position":
            control.update(
                sdk_method="set_servo_angle",
                joint_order_reference=f"robots.{robot_id}.components.{arm.arm}.joint_names",
                max_speed_rad_s=robot._max_joint_velocity,
                initial_speed_limit_rad_s=min(INIT_SYNC_JOINT_VELOCITY_RAD, robot._max_joint_velocity),
                initial_speed_limited_steps=INIT_SYNC_COMMANDS,
            )
        if name == "ee_pose":
            control.update(sdk_method="set_position_aa", reference_frame=base,
                           body_frame=tcp, rotation="quaternion_xyzw",
                           max_linear_speed_mm_s=robot.config.max_linear_velocity)
        if component == arm.gripper:
            grip = robot._gripper_param
            control.update(sdk_method="getset_tgpio_modbus_data", open_value=0.0, closed_value=1.0,
                           native_open=grip.open_pos, native_closed=grip.close_pos,
                           native_quantization="clip_to_endpoint_range_then_truncate_to_integer",
                           native_speed=grip.speed)
        controls.append(control)
        annotation = f"annotation/{component}/control_source"
        signals[annotation] = {
            "hdf5_group": "/" + annotation, "layout": "aligned_steps", "dtype": "uint8",
            "sample_shape": [], "robot_id": robot_id, "component_id": component,
            "labels": ["control_source"], "units": "categorical", "source": "annotation",
            "value_mapping": CONTROL_SOURCE, "aligned_action_stream": path, "clock_source_id": "host",
            "timestamp_semantics": "corresponding_action_submission",
        }
    robot_metadata = {
        "model": arm.setup["model"], "base_frame": base,
        "components": {
            arm.arm: {"joint_names": JOINT_NAMES, "joint_types": ["revolute"] * 7, "end_effector_frame": tcp},
            arm.gripper: {"type": "UFACTORY xArmGripper", "position_convention": "normalized_closedness",
                          "open_value": 0.0, "closed_value": 1.0},
        },
    }
    robot_metadata["teleoperator"] = "GELLO" if arm_action == "joint_position" else "SpaceMouse"
    if serial := getattr(robot.real_arm, "sn", None):
        robot_metadata["hardware_id"] = str(serial)
    return robot_metadata, controls, signals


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


def robot_camera_link(arm, world_offset):
    """The static robot-base-to-camera-rig transform, or the reason this recording has none."""
    base = arm.setup["base_frame"]
    link = arm.robot_camera
    if link["status"] == "available":
        calibration = link["calibration"]
        if world_offset_matches(calibration["controller_world_offset"], world_offset):
            return {"parent_frame": base, "child_frame": CAMERA_RIG_FRAME, "type": "static",
                    "T_parent_child": calibration["T_robot_base_from_camera_reference"],
                    "calibration_id": calibration["calibration_id"],
                    "source": "uf-robot-camera-calibrate", "residuals": calibration["residuals"]}, None
        reason = (f"the controller's world offset differs from the one robot-camera calibration "
                  f"{calibration['calibration_id']} was measured with; measure it again")
    else:
        reason = link["reason"]
    return None, {"parent_frame": base, "child_frame": CAMERA_RIG_FRAME, "reason": reason}


def xarm_requirements(arms):
    """Checks this collector adds before publishing; the shared validator stays setup-independent."""
    expected = {(arm.robot_id, component) for arm in arms for component in (arm.arm, arm.gripper)}

    def check(metadata):
        controlled = {(control["robot_id"], control["component_id"]) for control in metadata["control"]}
        if controlled != expected:
            raise ValueError("Episode validation failed: xArm controlled components")
    return check


class Episode(EpisodeFolder):
    """One trial of an xArm setup: collects aligned steps, then writes and publishes them."""

    def __init__(self, folder, session, number, arms, fps, *, collection_mode="teleoperation"):
        super().__init__(folder, session, number)
        if collection_mode not in ("teleoperation", "policy", "interactive"):
            raise ValueError(f"Unknown collection mode {collection_mode}.")
        self.arms, self.fps, self.collection_mode = arms, fps, collection_mode
        self.robots, self.controls, self.signals = {}, [], {}
        for arm in arms:
            robot_metadata, controls, signals = describe_signals(arm, fps)
            robot_metadata.update(describe_setup(arm.robot, arm.teleop))
            self.robots[arm.robot_id] = robot_metadata
            self.controls += controls
            self.signals.update(signals)
        self.steps = []
        self.command_failures = []
        self.acquisition_error = None
        self.origin_ns = None

    def add_step(self, step_ns, observations, actions, indices, *, interrupted=False, sources=None):
        """sources maps each controlled component to HUMAN or POLICY; interactive episodes must give it."""
        if sources is None:
            if self.collection_mode == "interactive":
                raise ValueError("Interactive steps need a control source per component.")
            label = HUMAN if self.collection_mode == "teleoperation" else POLICY
            sources = {control["component_id"]: label for control in self.controls}
        values = {**observations, **actions}
        for control in self.controls:
            key = control["action_stream"]
            sample = actions.get(key)
            if (sample is None and not interrupted) or (sample is not None and not sample[2]):
                self.command_failures.append({"step": len(self.steps), "component": control["component_id"]})
        self.steps.append((step_ns, values, indices, sources))

    def _samples(self, key, desc):
        annotation = desc.get("aligned_action_stream")
        for step_ns, samples, _, sources in self.steps:
            sample = samples.get(annotation or key)
            if sample is not None:
                value, stamp, valid = sample
                relative = stamp - self.origin_ns
                if key.startswith("observation/"):
                    # May be slightly negative: received just before the episode started.
                    valid = valid and 0 <= step_ns - stamp <= MAX_AGE_NS
                if annotation:
                    value = sources[desc["component_id"]]
                elif key.endswith("/ee_pose") and np.isfinite(value).all():
                    value = pose_to_m_xyzw(value)
                if valid or not key.startswith("observation/"):
                    yield value, relative, valid
                    continue
            yield np.full(desc["sample_shape"], np.nan) if desc["dtype"] == "float64" else 0, -1, False

    def finalize(self, outcome, camera_results, duration_ns):
        """Write, validate and publish the episode the operator chose to keep."""
        metadata, datasets = self._build(outcome, camera_results, duration_ns)
        self.publish(metadata, datasets, checks=[xarm_requirements(self.arms)])

    def _build(self, outcome, camera_results, duration_ns):
        reference_serial = next(iter(camera_results.values()))["reference_serial"]
        frames = {CAMERA_RIG_FRAME: {
            "axes": OPTICAL_AXES,
            "description": "Reference camera optical frame from the camera calibration archive",
            "hardware_id": reference_serial,
        }}
        reported = {key for _, samples, _, _ in self.steps for key in samples}
        signals, transforms, unresolved = {}, [], []
        for arm in self.arms:
            base, tcp = arm.setup["base_frame"], arm.setup["tcp_frame"]
            frames[base] = {"description": f"xArm controller base frame of {arm.setup['arm_id']}"}
            frames[tcp] = {"description": f"xArm controller-reported tool center point of {arm.setup['arm_id']}"}
            # Streams optional on this controller/firmware are only published if
            # the SDK actually reported them during this recording.
            optional = {f"observation/{arm.arm}/{name}" for name in ("ee_pose", "joint_velocity", "joint_effort")}
            signals.update({key: desc for key, desc in self.signals.items()
                            if desc["robot_id"] == arm.robot_id and (key not in optional or key in reported)})
            pose = f"observation/{arm.arm}/ee_pose"
            if pose in signals:
                transforms.append({"parent_frame": base, "child_frame": tcp, "type": "dynamic", "pose_stream": pose})
            else:
                unresolved.append({"parent_frame": base, "child_frame": tcp,
                                   "reason": "the controller reported no TCP pose during this recording"})
            link, gap = robot_camera_link(arm, self.robots[arm.robot_id]["calibration"]["world_offset"])
            if link:
                transforms.append(link)
            else:
                unresolved.append(gap)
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
            frames[transform["child_frame"]] = {"axes": OPTICAL_AXES}
            if clock:
                clocks[camera_id] = clock
        metadata = {
            "episode_id": self.episode_id, "episode_number": self.number,
            "session_id": self.session["session_id"], "setup_id": self.session["setup_id"],
            "user_id": self.session["user_id"], "user_name": self.session["user_name"],
            "task": {key: self.session["task_" + key] for key in ("id", "name", "instruction")},
            "started_at_utc": utc_string(self.started_at), "duration_ns": duration_ns,
            "num_timesteps": len(self.steps), "outcome": outcome, "collection_mode": self.collection_mode,
            "robots": self.robots, "control": self.controls, "signals": signals, "cameras": cameras,
            "timebase": {"unit": "ns", "origin": "episode_start", "clock": "host_monotonic",
                         "step_timestamp_path": "/steps/timestamp_ns",
                         "step_timestamp_semantics": "observation_selection_before_action",
                         "nominal_control_rate_hz": self.fps, "sources": clocks,
                         "negative_timestamps": "observations received shortly before the episode start"},
            "frames": frames, "transforms": transforms,
            "transform_convention": "p_parent = T_parent_child @ p_child; homogeneous column vectors; metres",
            "command_failures": self.command_failures,
        }
        if unresolved:
            metadata["unresolved_transforms"] = unresolved
        if missing_rgb:
            metadata["missing_rgb"] = missing_rgb
        if self.acquisition_error:
            metadata["acquisition_error"] = self.acquisition_error
        datasets = {"steps/timestamp_ns": np.asarray([stamp - self.origin_ns for stamp, *_ in self.steps],
                                                     dtype=np.int64)}
        for key, desc in signals.items():
            value, timestamp, valid = zip(*self._samples(key, desc), strict=True)
            datasets[key + "/value"] = np.asarray(value, dtype=desc["dtype"])
            datasets[key + "/timestamp_ns"] = np.asarray(timestamp, dtype=np.int64)
            datasets[key + "/valid"] = np.asarray(valid, dtype=np.bool_)
        for camera_id in cameras:
            result = camera_results[camera_id]
            group = f"cameras/{camera_id}/rgb"
            datasets[group + "/timestamp_ns"] = np.asarray(result["timestamps"], dtype=np.int64)
            datasets[group + "/frame_index"] = np.arange(len(result["timestamps"]), dtype=np.int64)
            datasets[group + "/timestamp_source"] = np.asarray(result["timestamp_sources"], dtype=np.uint8)
            datasets[f"steps/{group}/frame_index"] = np.asarray(
                [indices[camera_id] for _, _, indices, _ in self.steps], dtype=np.int64)
        return metadata, datasets
