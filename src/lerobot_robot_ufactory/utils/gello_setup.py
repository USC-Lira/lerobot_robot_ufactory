"""Configuration checks shared by the GELLO teleop and recording commands."""

import os
import sys
from pathlib import Path


def gello_pairs(cfg):
    """Return (name, follower config, leader config), without creating devices."""
    if cfg.teleop is None:
        return []
    teleop_type = getattr(cfg.teleop, "type", None)
    if teleop_type == "uf::gello_teleop":
        if cfg.robot.type != "uf::robot":
            raise ValueError("A single GELLO requires a single uf::robot.")
        return [("arm", cfg.robot, cfg.teleop)]
    if teleop_type != "uf::multiple_gello_teleop":
        return []
    if cfg.robot.type != "uf::multiple_robot":
        raise ValueError("Multiple GELLOs require uf::multiple_robot.")
    if not cfg.robot.robots or set(cfg.robot.robots) != set(cfg.teleop.teleops):
        raise ValueError("robot.robots and teleop.teleops must have the same nonempty keys.")
    return [(key, robot, cfg.teleop.teleops[key]) for key, robot in cfg.robot.robots.items()]


def validate_gello_config(cfg, *, check_ports=False):
    """Validate mappings; check_ports only inspects paths/permissions, never opens them."""
    if getattr(cfg.teleop, "type", None) == "uf::spacemouse_teleop":
        if cfg.robot.type != "uf::robot" or cfg.robot.control_space != "cartesian":
            raise ValueError("SpaceMouse requires a single uf::robot in Cartesian control space.")
        if bool(cfg.robot.gripper_type) != bool(cfg.teleop.use_gripper):
            raise ValueError("SpaceMouse use_gripper must match robot.gripper_type.")
    pairs = gello_pairs(cfg)
    ports, addresses = set(), set()
    for name, robot, teleop in pairs:
        if robot.type != "uf::robot" or teleop.type != "uf::gello_teleop":
            raise ValueError(f"{name}: expected uf::robot and uf::gello_teleop.")
        if robot.control_space != "joint" or robot.robot_dof != len(teleop.joint_ids):
            raise ValueError(
                f"{name}: joint control and matching robot_dof/joint_ids are required."
            )
        if len(teleop.joint_signs) != robot.robot_dof or any(
            sign not in (-1, 1) for sign in teleop.joint_signs
        ):
            raise ValueError(f"{name}: one joint_sign (+1 or -1) is required per joint.")
        if len(teleop.start_joints) != robot.robot_dof:
            raise ValueError(f"{name}: teleop.start_joints must match robot_dof (degrees).")
        ids = list(teleop.joint_ids)
        if teleop.gripper_id >= 0:
            ids.append(teleop.gripper_id)
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name}: motor IDs must be unique within each GELLO.")
        if robot.gripper_type and teleop.gripper_id < 0:
            raise ValueError(f"{name}: a follower gripper requires a GELLO gripper_id.")
        if robot.start_joints is not None and tuple(robot.start_joints) != tuple(
            teleop.start_joints
        ):
            raise ValueError(
                f"{name}: robot/teleop.start_joints must match, or robot.start_joints is null."
            )
        port = str(Path(teleop.port).expanduser().resolve())
        if port in ports or robot.robot_ip in addresses:
            raise ValueError("Each arm needs a distinct robot_ip and GELLO serial port.")
        ports.add(port)
        addresses.add(robot.robot_ip)
        if check_ports:
            if "REPLACE" in teleop.port or not Path(port).exists():
                raise ValueError(
                    f"{name}: set teleop.port to the connected GELLO's /dev/serial/by-id path."
                )
            if not os.access(port, os.R_OK | os.W_OK):
                raise PermissionError(
                    f"{name}: no read/write permission for {port}; check dialout membership."
                )
    return pairs


def confirm_gello_start(cfg):
    pairs = validate_gello_config(cfg, check_ports=True)
    if getattr(cfg.teleop, "type", None) == "uf::spacemouse_teleop":
        if not sys.stdin.isatty():
            raise RuntimeError("Start SpaceMouse control from an interactive terminal with an onsite operator.")
        input(
            f"SpaceMouse -> xArm {cfg.robot.robot_ip}. Clear the workspace and release the controller. "
            "Enter enables the arm and initializes/opens its gripper; Ctrl+C cancels: "
        )
        return
    if not pairs:
        return
    for name, robot, teleop in pairs:
        print(f"{name}: {teleop.port} -> xArm {robot.robot_ip}, gripper_type={robot.gripper_type}")
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Start GELLO control from an interactive terminal with an onsite operator."
        )
    input(
        "Clear the workspace; release GELLO triggers and hold leaders still. "
        "Enter enables the arm(s) and initializes/opens grippers; Ctrl+C cancels: "
    )


def lock_devices(cfg):
    """Lock every arm and GELLO port in cfg before opening any of them; returns the held locks.

    Must come first: the GELLO driver kills (SIGKILL) any program that has its port open, which
    would leave that program's arm running with no cleanup.
    """
    from lerobot_robot_ufactory.utils.system_lock import LockBusy, acquire_lock

    robot = cfg.robot
    robots = list(robot.robots.values()) if getattr(robot, "robots", None) else [robot]
    teleop = cfg.teleop
    teleops = list(teleop.teleops.values()) if getattr(teleop, "teleops", None) else [teleop]
    # A teleoperator can drive an xArm of its own (the mock teleop does), so lock those too.
    wanted = [(f"xarm-{c.robot_ip}", f"xArm {c.robot_ip}")
              for c in [*robots, *teleops] if getattr(c, "robot_ip", None)]
    wanted += [(f"gello-{Path(t.port).expanduser().resolve()}", f"GELLO {t.port}")
               for t in teleops if getattr(t, "port", None)]
    names = [name for name, _ in wanted]
    for name, label in wanted:
        if names.count(name) > 1:
            raise ValueError(f"The configuration uses {label} more than once.")
    held = []
    try:
        for name, label in wanted:
            try:
                held.append(acquire_lock(name))
            except LockBusy:
                raise ConnectionError(f"{label} is already in use by another teleoperation or recording "
                                      "program (possibly from another account). Close that program first.") from None
    except BaseException:
        release_locks(held)
        raise
    return held


def release_locks(held):
    from lerobot_robot_ufactory.utils.system_lock import release_lock

    for name in reversed(held):
        release_lock(name)


def check_and_confirm_start(cfg, *, check_only=False):
    """Report a configuration problem in one line instead of a traceback.

    Returns an exit code to stop with, or None to continue.
    """
    try:
        validate_gello_config(cfg)
        if check_only:
            return None
        confirm_gello_start(cfg)
    except (ValueError, PermissionError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):
        print("Cancelled before enabling the arm.", file=sys.stderr)
        return 130
    return None


def close_devices(*devices):
    """Attempt every cleanup and return any device shutdown errors."""
    import logging

    errors = []
    for device in devices:
        if device is not None:
            try:
                device.disconnect()
            except Exception as exc:
                errors.append(exc)
                logging.warning("Failed to close %s", type(device).__name__, exc_info=True)
    return errors


def hold_arm(robot):
    """Tracking has ended: stop the arm instead of letting it finish its last target."""
    if hasattr(robot, "hold"):
        robot.hold()


def enable_arm(robot):
    """Re-enable streamed targets after hold_arm()."""
    if hasattr(robot, "enable_motion"):
        robot.enable_motion()
