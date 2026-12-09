"""Physical setup files: setup_id, arms, camera names and robot-camera calibration.

A setup file lives in the ``setups`` folder next to the recording profiles. The
recorder picks the one whose arms match the profile, so operators never type a
setup ID. Example (config/liralab/setups/liralab_xarm7_right.yaml)::

    schema_version: 1
    setup_id: liralab_xarm7_right
    robots:
      robot_0:
        model: xArm7
        arm_id: arm216
        robot_ip: "192.168.1.216"
        components: {arm: arm, gripper: gripper}
        base_frame: robot_base
        tcp_frame: tcp
        robot_camera_calibration: ../calibration/robot_camera_arm216.json  # once measured
    cameras:
      external_0: {serial: "035622251296", role: external}
"""

from pathlib import Path

import numpy as np
import yaml

from lerobot_robot_ufactory.episode_format.common import read_json, safe_id, valid_transform

ROBOT_FIELDS = ("model", "arm_id", "robot_ip", "components", "base_frame", "tcp_frame")
CAMERA_ROLES = ("wrist", "external")
# Controller offsets that change the frame the arm reports its pose in.
WORLD_OFFSET_TOLERANCE = {"translation_m": 1e-4, "rotation_rpy_rad": 1e-4}


def setups_folder(profile_path):
    return Path(profile_path).expanduser().resolve().parent / "setups"


def load_setup(path):
    path = Path(path)
    setup = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(setup, dict) or setup.get("schema_version") != 1:
        raise ValueError(f"{path}: expected a schema_version 1 setup file.")
    setup_id = safe_id(setup.get("setup_id"), f"{path.name}: setup_id")
    if path.stem != setup_id:
        raise ValueError(f"{path}: the file name must be {setup_id}.yaml.")
    robots, cameras = setup.get("robots"), setup.get("cameras")
    if not isinstance(robots, dict) or not robots or not isinstance(cameras, dict):
        raise ValueError(f"{path}: robots and cameras are required.")
    names = {"arm ID": set(), "address": set(), "component": set(), "frame": set()}

    def unique(kind, value):
        if value in names[kind]:
            raise ValueError(f"{path}: {kind} {value!r} is used twice.")
        names[kind].add(value)

    for robot_id, robot in robots.items():
        safe_id(robot_id, f"{path.name}: robot ID")
        if not isinstance(robot, dict) or any(not robot.get(field) for field in ROBOT_FIELDS):
            raise ValueError(f"{path}: robot {robot_id} needs {', '.join(ROBOT_FIELDS)}.")
        unique("arm ID", robot["arm_id"])
        unique("address", str(robot["robot_ip"]))
        if set(robot["components"]) != {"arm", "gripper"}:
            raise ValueError(f"{path}: robot {robot_id} components must name its arm and gripper.")
        for component in robot["components"].values():
            unique("component", safe_id(component, f"{path.name}: component ID"))
        for frame in (robot["base_frame"], robot["tcp_frame"]):
            unique("frame", safe_id(frame, f"{path.name}: frame name"))
    serials = set()
    for camera_id, camera in cameras.items():
        safe_id(camera_id, f"{path.name}: camera ID")
        if not isinstance(camera, dict) or camera.get("role") not in CAMERA_ROLES or not camera.get("serial"):
            raise ValueError(f"{path}: camera {camera_id} needs a serial and a role ({', '.join(CAMERA_ROLES)}).")
        if str(camera["serial"]) in serials:
            raise ValueError(f"{path}: camera serial {camera['serial']} is listed twice.")
        serials.add(str(camera["serial"]))
    setup["path"] = str(path.resolve())
    return setup


def load_setups(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"No setup folder at {folder}.")
    setups = [load_setup(path) for path in sorted(folder.glob("*.yaml"))]
    if len({setup["setup_id"] for setup in setups}) != len(setups):
        raise ValueError(f"Two files in {folder} declare the same setup_id.")
    return setups


def _field(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def profile_arms(robot_config):
    """(profile key, arm ID, address) for each arm a recording profile drives; key is '' for one arm."""
    children = _field(robot_config, "robots")
    if _field(robot_config, "type") == "uf::multiple_robot":
        if not children:
            raise ValueError("The profile lists no robots.")
        return [(key, _field(child, "id"), str(_field(child, "robot_ip"))) for key, child in children.items()]
    return [("", _field(robot_config, "id"), str(_field(robot_config, "robot_ip")))]


def match_setup(robot_config, setups):
    """The one setup whose arms are exactly the profile's arms, with each arm's profile key."""
    arms = profile_arms(robot_config)
    wanted = {(arm_id, address) for _, arm_id, address in arms}
    matches = [setup for setup in setups
               if {(robot["arm_id"], str(robot["robot_ip"])) for robot in setup["robots"].values()} == wanted]
    described = ", ".join(f"{arm_id} at {address}" for _, arm_id, address in arms)
    if not matches:
        raise ValueError(f"No setup file describes exactly these arms: {described}. "
                         "Add one to the setups folder next to the profile.")
    if len(matches) > 1:
        raise ValueError(f"Several setup files describe {described}.")
    setup = matches[0]
    by_arm = {(robot["arm_id"], str(robot["robot_ip"])): robot_id for robot_id, robot in setup["robots"].items()}
    return {**setup, "profile_keys": {by_arm[(arm_id, address)]: key for key, arm_id, address in arms}}


def check_matches_profile(setup, robot_config):
    """The recorder re-checks the setup chosen during camera preflight against its own profile."""
    arms = {(key, arm_id, address) for key, arm_id, address in profile_arms(robot_config)}
    expected = {(setup["profile_keys"][robot_id], robot["arm_id"], str(robot["robot_ip"]))
                for robot_id, robot in setup["robots"].items()}
    if arms != expected:
        raise ValueError(f"The profile's arms do not match setup {setup['setup_id']}.")


def robot_camera_links(setup, camera_calibration_id, reference_serial):
    """Per robot: the measured robot-base-to-camera-rig transform, or why there is none."""
    links = {}
    for robot_id, robot in setup["robots"].items():
        name = robot.get("robot_camera_calibration")
        if not name:
            links[robot_id] = {"status": "unavailable",
                               "reason": f"robot-camera calibration not yet measured for {robot['arm_id']}"}
            continue
        path = (Path(setup["path"]).parent / name).resolve()
        if not path.exists():
            links[robot_id] = {"status": "unavailable", "reason": (
                f"robot-camera calibration not yet measured for {robot['arm_id']} (no {path.name})")}
            continue
        result = load_robot_camera_calibration(path)
        if result["arm"] != {"arm_id": robot["arm_id"], "robot_ip": str(robot["robot_ip"])}:
            raise ValueError(f"{path} was measured for another arm.")
        if result["camera_calibration_id"] != camera_calibration_id or result["camera_reference_serial"] != reference_serial:
            links[robot_id] = {
                "status": "unavailable",
                "reason": (f"robot-camera calibration {result['calibration_id']} was measured against camera "
                           f"calibration {result['camera_calibration_id']}, but {camera_calibration_id} is active; "
                           "measure it again"),
            }
            continue
        links[robot_id] = {"status": "available", "calibration": result}
    return links


def load_robot_camera_calibration(path):
    result = read_json(Path(path))
    required = ("calibration_id", "arm", "camera_calibration_id", "camera_reference_serial",
                "T_robot_base_from_camera_reference", "controller_world_offset", "residuals")
    if (not isinstance(result, dict) or result.get("kind") != "robot_camera_calibration"
            or result.get("schema_version") != 1 or any(field not in result for field in required)):
        raise ValueError(f"{path} is not a robot-camera calibration file.")
    if result.get("status") != "PASS":
        raise ValueError(f"{path} did not pass its accuracy checks; it cannot be used.")
    if not valid_transform(result["T_robot_base_from_camera_reference"]):
        raise ValueError(f"{path} holds an invalid transform.")
    return result


def world_offset_matches(measured, current):
    """True if the controller still reports poses in the frame the calibration was measured in."""
    if "status" in measured or "status" in current:
        return False
    return all(np.allclose(measured[key], current[key], atol=tolerance)
               for key, tolerance in WORLD_OFFSET_TOLERANCE.items())
