#!/usr/bin/env python

import fcntl
import os
import re
import tempfile
import time
import math
import logging
import struct
from pathlib import Path
import numpy as np
from enum import IntEnum
from dataclasses import dataclass
from threading import Thread, Event, Lock
from contextlib import ExitStack
from lerobot.robots import Robot
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot_robot_ufactory.devices.pika import PikaDevice
from .uf_robot_config import UFRobotConfig
from xarm.wrapper import XArmAPI
from xarm.core.utils import convert
from xarm.x3.code import APIState

## Configurations:
INIT_SYNC_JOINT_VELOCITY_RAD = 0.2
INIT_SYNC_COMMANDS = 20  # Joint commands at the slow speed after each (re)configure.
POSITION_MOVE_TIMEOUT_S = 30.0
POSITION_MOVE_POLL_S = 0.05
RT_FEEDBACK_MAX_AGE_NS = 100_000_000

CARTESIAN_OBS_KEYS = [
    "pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz",
    # un-comment if you need more features below:
    # "velo.x", "velo.y", "velo.z", "velo.rx", "velo.ry", "velo.rz",
]

CARTESIAN_ACTION_KEYS = [
    "pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz",
]

ARM_LOCK_DIR = Path(tempfile.gettempdir())


def acquire_arm_lock(robot_ip):
    """Take the one lock per arm shared by every program and every account on this computer.

    The lock is released automatically if the process exits or crashes.
    """
    path = ARM_LOCK_DIR / f"lerobot-ufactory-xarm-{re.sub(r'[^A-Za-z0-9.]', '_', str(robot_ip))}.lock"
    try:
        while True:
            try:
                fd = os.open(path, os.O_RDONLY)
                break
            except FileNotFoundError:
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
                except FileExistsError:
                    continue  # Another program created it first; open theirs.
                os.fchmod(fd, 0o644)  # Other accounts must be able to open it too.
                break
    except PermissionError as exc:
        raise ConnectionError(f"Cannot open the arm lock {path}. Ask an administrator to delete it.") from exc
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise ConnectionError(
            f"xArm {robot_ip} is already in use by another teleoperation or recording program "
            "(possibly from another account). Close that program first."
        ) from None
    return fd


class GripperType(IntEnum):
    NoGripper = 0
    xArmGripper = 1
    xArmGripperG2 = 2
    BioGripperG2 = 3
    PikaGripper = 10
    RobotiqGripper = 11


class _ConfigurationCancelled(Exception):
    pass


@dataclass
class GripperParam:
    name: str
    open_pos: int
    close_pos: int
    speed: int = 0
    force: int = 0
    gripper_norm: float = 0

    def get_grippos(self, gripper_norm):
        pos = self.open_pos + gripper_norm * (self.close_pos - self.open_pos)
        min_pos, max_pos = min(self.open_pos, self.close_pos), max(self.open_pos, self.close_pos)
        return int(min(max(min_pos, pos), max_pos))

    def get_gripper_norm(self, grippos):
        if grippos is None:
            return self.gripper_norm
        self.gripper_norm = (self.open_pos - grippos) / (self.open_pos - self.close_pos)
        return self.gripper_norm


class UFRobot(Robot, Thread):

    config_class = UFRobotConfig
    name = "UFACTORY Robot"

    def __init__(self, config: UFRobotConfig, prefix=''):
        super().__init__(config)
        Thread.__init__(self)
        self.prefix = '' if not prefix else f"{prefix}."
        self.config = config
        self._dof = config.robot_dof 
        if self._dof is None or (not self._dof in (5, 6, 7)):
            raise ValueError(f"Please specify the correct DOF uf_robot!, got {self._dof}")
        
        self._control_space = self.config.control_space

        self.real_arm = None
        self._arm_lock = None
        cameras_args = self.config.cameras_args or {}
        self.camera_width = cameras_args.get('w', 0)
        self.camera_height = cameras_args.get('h', 0)
        self.cameras = make_cameras_from_configs(config.cameras)

        self._is_connected = False
        self._is_calibrated =True

        self.logs = {}
        self.capture_episode_signals = False
        self.observation_samples = {}
        self.action_samples = {}

        self._cmd_cnt = 0

        self._max_joint_velocity = math.radians(self.config.max_joint_velocity)
        self._max_linear_velocity = self.config.max_linear_velocity

        if self.config.start_tcp_pose and len(self.config.start_tcp_pose) >= 6:
            self._start_tcp_pose = list(self.config.start_tcp_pose[:3]) + list(map(math.radians, self.config.start_tcp_pose[3:6]))
        else:
            self._start_tcp_pose = None
        if self.config.start_joints:
            self._start_joints = list(map(math.radians, self.config.start_joints))
        else:
            self._start_joints = None

        self.report_stop_event = Event()
        self._rt_report_normal = False
        self.rt_receive_ns = None
        self._rt_observation_ns = None
        self._update_lock = Lock()
        self._use_rt_report = (self._control_space == "cartesian") # Cartesian observations must utilize rt_report
        self._cart_obs_has_vel = any('velo.' in key for key in CARTESIAN_OBS_KEYS)
        self._jnt_obs_has_vel = self.config.observe_joint_vel

        self._gripper_type = self.config.gripper_type
        if self._gripper_type == GripperType.xArmGripper:
            gripper_speed = 5000 if self.config.gripper_speed < 0 else min(max(50, self.config.gripper_speed), 5000)
            gripper_force = 50 if self.config.gripper_force < 0 else self.config.gripper_force # # not support
            self._gripper_param = GripperParam('xArmGripper', open_pos=800, close_pos=0, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.xArmGripperG2:
            speed = 225 if self.config.gripper_speed < 0 else min(max(15, self.config.gripper_speed), 225)
            gripper_speed = int(((speed * 60) / 9.88235 + 140) / 0.4)
            gripper_force = 50 if self.config.gripper_force < 0 else min(max(1, self.config.gripper_force), 100)
            self._gripper_param = GripperParam('xArmGripperG2', open_pos=84, close_pos=0, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.BioGripperG2:
            gripper_speed = 2000 if self.config.gripper_speed < 0 else min(max(500, self.config.gripper_speed), 4500)
            gripper_force = 100 if self.config.gripper_force < 0 else min(max(1, self.config.gripper_force), 100)
            self._gripper_param = GripperParam('BioGripperG2', open_pos=150, close_pos=71, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.PikaGripper:
            self.pika_device = PikaDevice(2, pika_gripper_port=self.config.gripper_port)
            self.pika_gripper = self.pika_device.pika_gripper
            logger = logging.getLogger('pika.gripper')
            logger.setLevel(logging.WARNING)
            gripper_speed = 0 if self.config.gripper_speed < 0 else self.config.gripper_speed # not support
            gripper_force = 0 if self.config.gripper_force < 0 else self.config.gripper_force # not support
            self._gripper_param = GripperParam('PikaGripper', open_pos=100, close_pos=0, speed=gripper_speed, force=gripper_force)
        elif self._gripper_type == GripperType.RobotiqGripper:
            gripper_speed = 255 if self.config.gripper_speed < 0 else min(max(1, self.config.gripper_speed), 255)
            gripper_force = 255 if self.config.gripper_force < 0 else min(max(1, self.config.gripper_force), 255)
            self._gripper_param = GripperParam('RobotiqGripper', open_pos=0, close_pos=0xFF, speed=gripper_speed, force=gripper_force)
        else: # no gripper or not support
            self._gripper_type = 0
            self._gripper_param = GripperParam('NoGripper', open_pos=0, close_pos=0, speed=0, force=0)

    @property
    def _robot_state_features(self)-> dict:
        if self._control_space == "joint":
            state_features = {f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)}
            if self._jnt_obs_has_vel:
                state_features.update({f"{self.prefix}J{motor}.vel": float for motor in range(1, self._dof+1)})
            if self._gripper_type > GripperType.NoGripper:
                state_features.update({f"{self.prefix}gripper.pos": float})
        elif self._control_space == "cartesian":
            state_features = {f"{self.prefix}{key}": float for key in CARTESIAN_OBS_KEYS}
            if self._gripper_type > GripperType.NoGripper:
                state_features.update({f"{self.prefix}gripper.pos": float})
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        return state_features

    @property
    # CHECK!! channel first or last?
    def _cam_features(self) -> dict:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            camera_width = self.camera_width if self.camera_width != 0 else cam.width
            camera_height = self.camera_height if self.camera_height != 0 else cam.height
            cam_ft[f"{self.prefix}{cam_key}"] = (camera_height, camera_width, 3)
            # cam_ft[f"{self.prefix}{cam_key}"] = (cam.height, cam.width, 3)
        return cam_ft

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._robot_state_features, **self._cam_features}

    @property
    def action_features(self)-> dict:
        if self._control_space == "joint":
            action_ft = {f"{self.prefix}J{motor}.pos": float for motor in range(1, self._dof+1)}
        elif self._control_space == "cartesian":
            action_ft = {f"{self.prefix}{key}": float for key in CARTESIAN_ACTION_KEYS}
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        # Consider adding velocity configuration ??
        if self._gripper_type > GripperType.NoGripper:
            action_ft.update({f"{self.prefix}gripper.pos": float})
        return action_ft

    def connect(self, calibrate: bool = True) -> None:
        self._arm_lock = acquire_arm_lock(self.config.robot_ip)
        try:
            self.real_arm = XArmAPI(self.config.robot_ip)
            time.sleep(0.2)
            self._is_connected = self.real_arm.connected
            if not self._is_connected:
                print(f"UF Robot connection Failed, please check the hardware availability at ip: {self.config.robot_ip}")
                raise ConnectionError()

            if self._dof != self.real_arm.axis:
                self._is_connected = False
                raise ConnectionError(f"Real Robot DOF({self.real_arm.axis}) does not match config ({self._dof})")

            for cam in self.cameras.values():
                cam.connect()
                self._is_connected = self._is_connected and cam.is_connected

            if not self._is_connected:
                raise ConnectionError("Could not connect to all cameras, check that all cameras are plugged-in.")

            # if self._gripper_type == GripperType.PikaGripper:
            #     if not self.pika_gripper.connect():
            #         print('Could not connect to pika gripper.')
            #         raise ConnectionError()

            self.configure()
            if calibrate:
                self.calibrate()

            self.real_arm.set_linear_spd_limit_factor(2.0)

            self._is_connected = True
        except BaseException:
            try:
                self.disconnect()
            except Exception:
                logging.warning("Cleanup after xArm connection failure did not complete cleanly.", exc_info=True)
            raise

    @staticmethod
    def _require_setup_status(result, operation):
        status = result[0] if isinstance(result, tuple) else result
        if isinstance(status, int) and status != APIState.NORMAL:
            raise ConnectionError(f"xArm {operation} failed (SDK code {status}).")

    def configure(self, *, stop_requested=None) -> None:
        def call(method, *args, **kwargs):
            if stop_requested and stop_requested():
                raise _ConfigurationCancelled
            result = method(*args, **kwargs)
            if stop_requested and stop_requested():
                raise _ConfigurationCancelled
            if stop_requested is not None or self.capture_episode_signals:
                self._require_setup_status(result, getattr(method, "__name__", "controller setup"))
            return result

        def move(method, *args, **kwargs):
            if stop_requested is None:
                if self.capture_episode_signals:
                    kwargs["timeout"] = POSITION_MOVE_TIMEOUT_S
                return call(method, *args, wait=True, **kwargs)
            if stop_requested():
                raise _ConfigurationCancelled
            result = method(*args, wait=False, **kwargs)
            self._require_setup_status(result, "submit starting position")
            if not self._wait_for_position_move(stop_requested):
                raise _ConfigurationCancelled
            return result

        try:
            self._configure_hardware(call, move)
        except _ConfigurationCancelled:
            return

    def _configure_hardware(self, call, move) -> None:
        self._cmd_cnt = 0  # Every (re)start syncs to the leader slowly again.
        call(self.real_arm.motion_enable)
        call(self.real_arm.clean_error)
        call(self.real_arm.set_mode, 0)  # set to idle mode
        call(self.real_arm.set_state, 0)  # set to start state
        time.sleep(0.5)

        _, err_warn = call(self.real_arm.get_err_warn_code)
        if err_warn[0] != 0:
            raise RuntimeError(f"Failed to set correct state to UF robot! Controller Error code: {err_warn[0]} !")

        if self._gripper_type > GripperType.NoGripper:
            self.real_arm._arm._baud_checkset = True
            try:
                if self._gripper_type == GripperType.xArmGripper:
                    call(self.real_arm.set_gripper_enable, True)
                    call(self.real_arm.set_gripper_mode, 0)
                    call(self.real_arm.set_gripper_speed, self._gripper_param.speed)
                    call(self.real_arm.set_gripper_position, self._gripper_param.open_pos)
                elif self._gripper_type == GripperType.xArmGripperG2:
                    call(self.real_arm.set_gripper_enable, True)
                    call(self.real_arm.set_gripper_mode, 0)
                    call(self.real_arm.set_gripper_g2_position, self._gripper_param.open_pos)
                elif self._gripper_type == GripperType.BioGripperG2:
                    _, mode = call(self.real_arm.get_bio_gripper_control_mode)
                    if mode != 1:
                        call(self.real_arm.set_bio_gripper_control_mode, 1)
                    call(self.real_arm.set_bio_gripper_enable, True)
                    call(self.real_arm.open_bio_gripper)
                elif self._gripper_type == GripperType.PikaGripper:
                    call(self.pika_gripper.enable)
                    time.sleep(0.5)
                    call(self.pika_gripper.set_gripper_distance, self._gripper_param.open_pos)
                elif self._gripper_type == GripperType.RobotiqGripper:
                    call(self.real_arm.robotiq_reset)
                    call(self.real_arm.robotiq_set_activate, wait=True)
                    call(self.real_arm.robotiq_set_position, self._gripper_param.open_pos, wait=True)
                self._gripper_param.gripper_norm = 0.0  # Normalized closedness: just opened.
            finally:
                self.real_arm._arm._baud_checkset = False
            _, err_warn = call(self.real_arm.get_err_warn_code)
            if err_warn[0] != 0:
                raise RuntimeError(f"Failed to set correct state to Gripper! Controller Error code: {err_warn[0]} !")
        
        if self._start_joints is not None:
            code = move(
                self.real_arm.set_servo_angle,
                angle=self._start_joints, speed=self._max_joint_velocity,
                is_radian=True,
            )
            if code != 0:
                raise RuntimeError(f"Failed to reach starting joints: SDK code {code}")
        if self._start_tcp_pose is not None:
            move(self.real_arm.set_position, *self._start_tcp_pose, speed=100, is_radian=True)
            _, self._start_joints = call(self.real_arm.get_servo_angle, is_radian=True)
            self._start_tcp_pose = None

        if self._control_space == "joint":
            call(self.real_arm.set_mode, 6)
        elif self._control_space == "cartesian":
            call(self.real_arm.set_mode, 7)
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")

        call(self.real_arm.set_state, 0)

        _, err_warn = call(self.real_arm.get_err_warn_code)
        if err_warn[0] != 0:
            raise RuntimeError(f"Failed to set correct state to UF robot! Controller Error code: {err_warn[0]} !")

        if self._use_rt_report:
            if self.ident is None:
                self.start()
            elif not self.is_alive():
                raise ConnectionError("xArm real-time feedback stopped. Reconnect the robot before continuing.")
        time.sleep(0.2)

    def hold(self) -> None:
        """Stop the arm where it is: call whenever tracking ends (trial end, pause).

        The arm is speed-limited, so it lags a fast leader. Without a stop it keeps moving
        toward the last target it was sent. Call enable_motion() before sending targets again.
        """
        if self.real_arm is not None and self.real_arm.connected:
            self._require_setup_status(self.real_arm.set_state(4), "stop controller")

    def enable_motion(self) -> None:
        """Re-enable streamed targets after hold()."""
        mode = 6 if self._control_space == "joint" else 7
        self._require_setup_status(self.real_arm.set_mode(mode), "set control mode")
        self._require_setup_status(self.real_arm.set_state(0), "enable control state")

    def calibrate(self) -> None:
        self._is_calibrated = True
        pass # CHECK! currently No-op

    def get_observation(self) -> dict[str, np.ndarray]:
        obs_dict = {}

        capture = self.capture_episode_signals
        if capture:
            self.observation_samples = {}

        before_read_t = time.perf_counter()
        if self._control_space == "joint":
            code, states = self.real_arm.get_joint_states(is_radian=True, num=3)
            if capture:
                received = time.monotonic_ns()
                if (code or not states or states[0] is None or len(states[0]) < self._dof
                        or not np.isfinite(states[0][:self._dof]).all()):
                    raise ConnectionError(f"xArm joint feedback unavailable (SDK code {code}).")
                velocity = states[1] if len(states) > 1 else None
                self._observe_episode_joints(states[0], velocity, received)
                if len(states) > 2 and states[2] is not None and len(states[2]) >= self._dof:
                    self._observe_episode("arm/joint_effort", states[2][:self._dof], received)
            pos_list = states[0].copy()
            obs_dict = {f"{self.prefix}J{k+1}.pos": pos_list[k] for k in range(self._dof)}
            if self._jnt_obs_has_vel:
                vel_list = states[1].copy()
                obs_dict.update({f"{self.prefix}J{k+1}.vel": vel_list[k] for k in range(self._dof)})
        elif self._control_space == "cartesian":
            with self._update_lock:
                received = self._require_fresh_rt_feedback()
                self._rt_observation_ns = received
                pos_list = self.rt_actual_tcp_pose.copy()
                vel_list = self.rt_actual_tcp_speed.copy()
                # pos_cmd_list = self.rt_cmd_tcp_pose.copy()
                # vel_cmd_list = self.rt_cmd_tcp_vel.copy()
                if capture:
                    self._observe_episode_joints(self.rt_actual_joint_pos, self.rt_actual_joint_speed, received)
                    self._observe_episode("arm/ee_pose", pos_list, received)

            obs_dict = {f"{self.prefix}pose.x": pos_list[0], f"{self.prefix}pose.y": pos_list[1], f"{self.prefix}pose.z": pos_list[2], f"{self.prefix}pose.rx": pos_list[3], f"{self.prefix}pose.ry": pos_list[4], f"{self.prefix}pose.rz": pos_list[5]}
            if self._cart_obs_has_vel:
                obs_dict.update({f"{self.prefix}velo.x": vel_list[0], f"{self.prefix}velo.y": vel_list[1], f"{self.prefix}velo.z": vel_list[2], f"{self.prefix}velo.rx": vel_list[3], f"{self.prefix}velo.ry": vel_list[4], f"{self.prefix}velo.rz": vel_list[5]})
        else:
            raise ValueError(f"Please check the given control space of uf_robot! got {self._control_space}")
        
        if self._gripper_type > GripperType.NoGripper:
            if self._gripper_type == GripperType.xArmGripper:
                result = self.real_arm.get_gripper_position()
                # The SDK returns a bare error code, not (code, position), on a gripper fault.
                code, grippos = result if isinstance(result, (tuple, list)) else (result, None)
                if capture:
                    received = time.monotonic_ns()
                    if code or grippos is None or not np.isfinite(grippos):
                        raise ConnectionError(f"xArm gripper feedback unavailable (SDK code {code}).")
                grippos_norm = self._gripper_param.get_gripper_norm(grippos)
                if capture:
                    self._observe_episode("gripper/gripper_position", [np.clip(grippos_norm, 0, 1)], received)
            elif self._gripper_type == GripperType.xArmGripperG2:
                code, grippos = self.real_arm.get_gripper_g2_position()
                grippos_norm = self._gripper_param.get_gripper_norm(grippos)
            elif self._gripper_type == GripperType.BioGripperG2:
                code, grippos = self.real_arm.get_bio_gripper_g2_position()
                grippos_norm = self._gripper_param.get_gripper_norm(grippos)
            elif self._gripper_type == GripperType.PikaGripper:
                grippos = self.pika_gripper.get_gripper_distance()
                grippos_norm = self._gripper_param.get_gripper_norm(grippos)
            elif self._gripper_type == GripperType.RobotiqGripper:
                self.real_arm.robotiq_get_status(number_of_registers=3)
                grippos = self.real_arm.robotiq_status['gPO']  # 0..255
                grippos_norm = self._gripper_param.get_gripper_norm(grippos) # 0=open, 1=closed
            self.logs["read_pos_dt_s"] = time.perf_counter() - before_read_t
            obs_dict[f"{self.prefix}gripper.pos"] = grippos_norm

        if capture and self._control_space == "joint":
            code, pose = self.real_arm.get_position_aa(is_radian=True)
            received = time.monotonic_ns()
            if not code and pose is not None:
                self._observe_episode("arm/ee_pose", pose[:6], received)

        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            before_camread_t = time.perf_counter()
            frame = cam.async_read()
            shape = frame.shape
            if (self.camera_height > 0 and self.camera_height != shape[0]) or (self.camera_width > 0 and self.camera_width != shape[1]):
                camera_width = self.camera_width if self.camera_width != 0 else shape[1]
                camera_height = self.camera_height if self.camera_height != 0 else shape[0]
                import cv2
                frame = cv2.resize(frame, (camera_width, camera_height), interpolation=cv2.INTER_AREA)
            obs_dict[f"{self.prefix}{cam_key}"] = frame
            self.logs[f"async_read_camera_{cam_key}_dt_s"] = time.perf_counter() - before_camread_t

        return obs_dict

    def _observe_episode(self, key, values, received):
        values = np.array(values, dtype=np.float64)
        self.observation_samples["observation/" + key] = (values, received, bool(np.isfinite(values).all()))

    def _observe_episode_joints(self, position, velocity, received):
        self._observe_episode("arm/joint_position", position[:self._dof], received)
        if velocity is not None and len(velocity) >= self._dof:
            self._observe_episode("arm/joint_velocity", velocity[:self._dof], received)

    def _require_fresh_rt_feedback(self, *, for_action=False):
        # Called with the report lock held. An action needs the exact sample
        # used by get_observation, even if a newer packet has since arrived.
        stamp = self._rt_observation_ns if for_action else self.rt_receive_ns
        if stamp is None and for_action:
            stamp = self.rt_receive_ns
        if not self._rt_report_normal or stamp is None or time.monotonic_ns() - stamp > RT_FEEDBACK_MAX_AGE_NS:
            raise ConnectionError("xArm real-time feedback is unavailable or stale.")
        return stamp

    def _send_command(self, key, values, command, *args, **kwargs):
        if not self.capture_episode_signals:
            return command(*args, **kwargs)
        submitted = time.monotonic_ns()
        sample = np.asarray(values, dtype=np.float64)
        self.action_samples["action/" + key] = (sample, submitted, False)
        result = command(*args, **kwargs)
        code = result[0] if isinstance(result, (list, tuple)) else result
        self.action_samples["action/" + key] = (sample, submitted, code == 0)
        if code in (APIState.NOT_CONNECTED, APIState.NO_TCP, APIState.RES_TIMEOUT, APIState.WAIT_FINISH_TIMEOUT):
            raise ConnectionError(f"xArm connection failure submitting {key} (SDK code {code}).")
        if code != 0:
            logging.error("xArm rejected %s command (SDK code %s).", key, code)
        return code

    def _write_gripper_target(self, packet):
        code, response = self.real_arm.getset_tgpio_modbus_data(packet)
        if code == APIState.NORMAL:
            if len(response) >= 3 and list(response[:2]) == [packet[0], packet[1] | 0x80]:
                code = 0x80 + response[2]
            elif len(response) < 6:
                code = APIState.MODBUS_ERR_LENG
            elif list(response[:6]) != packet[:6]:
                code = APIState.RET_IS_INVALID
        return code, response

    def _wait_for_position_move(self, stop_requested):
        deadline = time.monotonic() + POSITION_MOVE_TIMEOUT_S
        idle_reads = 0
        # Like the SDK, require a longer run of idle readings until activity is observed.
        required_idle_reads = 10
        while not stop_requested():
            if time.monotonic() >= deadline:
                raise TimeoutError("xArm position move did not finish before the timeout.")
            code, state = self.real_arm.get_state()
            self._require_setup_status(code, "read position move state")
            if state >= 4 or self.real_arm.error_code:
                raise ConnectionError(f"xArm stopped during a position move (state {state}, controller error {self.real_arm.error_code}).")
            if state in (0, 1):
                required_idle_reads = 2
            if state == 2 and not stop_requested():
                code, queued = self.real_arm.get_cmdnum()
                self._require_setup_status(code, "read position move queue")
                idle_reads = idle_reads + 1 if queued == 0 else 0
                if idle_reads >= required_idle_reads and not stop_requested():
                    return True
            else:
                idle_reads = 0
            if not stop_requested():
                time.sleep(POSITION_MOVE_POLL_S)
        self._require_setup_status(self.real_arm.set_state(4), "stop controller")
        return False

    def send_action(self, action: dict, *, stop_requested=None) -> np.ndarray:
        if self.capture_episode_signals:
            self.action_samples = {}
        if not self._is_connected or (self.capture_episode_signals and not self.real_arm.connected):
            raise ConnectionError("xArm is disconnected.")
        if self.real_arm.error_code != 0:
            return action
        if self.config.no_action or (stop_requested and stop_requested()):
            return action
        if self.capture_episode_signals:
            keys = self.action_features
            try:
                targets = np.asarray([action[key] for key in keys])
            except (KeyError, ValueError, TypeError) as exc:
                raise OSError("xArm action must contain a numeric target for each controlled axis and gripper.") from exc
            if targets.shape != (len(keys),) or targets.dtype.kind not in "fiu" or not np.isfinite(targets).all():
                raise OSError("xArm action targets must be finite scalars.")

        before_write_t = time.perf_counter()
        if self._control_space == "joint":
            # first sync with gello or other control device SLOWLY!
            jnt_spd = (min(INIT_SYNC_JOINT_VELOCITY_RAD, self._max_joint_velocity)
                       if self._cmd_cnt < INIT_SYNC_COMMANDS else self._max_joint_velocity)
            first_joint_command = self._cmd_cnt == 0
            cancellable_wait = first_joint_command and self.capture_episode_signals and stop_requested is not None

            cmd_list = [0]*(self._dof)
            for i in range(self._dof):
                cmd_list[i] = action[f"{self.prefix}J{i+1}.pos"]

            mode = 0 if first_joint_command else 6
            if self.real_arm.mode != mode:
                result = self.real_arm.set_mode(mode)
                if self.capture_episode_signals:
                    self._require_setup_status(result, "set control mode")
                if stop_requested and stop_requested():
                    return action
                result = self.real_arm.set_state(0)
                if self.capture_episode_signals:
                    self._require_setup_status(result, "enable control state")
                time.sleep(0.1)

            if stop_requested and stop_requested():
                return action
            arm_result = self._send_command("arm/joint_position", cmd_list, self.real_arm.set_servo_angle,
                               angle=cmd_list, speed=jnt_spd, is_radian=True,
                               wait=first_joint_command and not cancellable_wait)
            if cancellable_wait and arm_result == APIState.NORMAL and not self._wait_for_position_move(stop_requested):
                return action
        elif self._control_space == "cartesian": # unit: mm?
            lin_spd = self._max_linear_velocity

            cmd_list = [action[f"{self.prefix}pose.x"], action[f"{self.prefix}pose.y"], action[f"{self.prefix}pose.z"], action[f"{self.prefix}pose.rx"], action[f"{self.prefix}pose.ry"], action[f"{self.prefix}pose.rz"]]
            with self._update_lock:
                self._require_fresh_rt_feedback(for_action=True)
            if stop_requested and stop_requested():
                return action
            arm_result = self._send_command("arm/ee_pose", cmd_list, self.real_arm.set_position_aa,
                               axis_angle_pose=cmd_list, speed=lin_spd, is_radian=True, wait=False)
            # self.real_arm.set_position(*cmd_list, radius=0, speed=lin_spd, is_radian=True, wait=False)

        if self.capture_episode_signals and arm_result != APIState.NORMAL:
            return action
        if self._cmd_cnt < 99999:
            self._cmd_cnt += 1 # CHECK!! possibility of overflow?
        if stop_requested and stop_requested():
            return action
        if self._gripper_type > GripperType.NoGripper:
            gripper_norm = action[f"{self.prefix}gripper.pos"]
            if self._gripper_type == GripperType.xArmGripper:
                grippos = self._gripper_param.get_grippos(gripper_norm)
                modbus_datas = [0x08, 0x10, 0x07, 0x00, 0x00, 0x02, 0x04]
                modbus_datas.extend(list(struct.pack('>i', grippos)))
                grip = self._gripper_param
                closedness = (grip.open_pos - grippos) / (grip.open_pos - grip.close_pos)
                write_target = (self._write_gripper_target if self.capture_episode_signals
                                else self.real_arm.getset_tgpio_modbus_data)
                self._send_command("gripper/gripper_position", [closedness], write_target, modbus_datas)
                # self.real_arm.set_gripper_position(grippos, wait=False, wait_motion=False) # CHECK! the command unit
            elif self._gripper_type == GripperType.xArmGripperG2:
                grippos = self._gripper_param.get_grippos(gripper_norm)
                grippos = int((math.degrees(math.asin((grippos - 16) / 110)) + 8.33) * 18.28)
                modbus_datas = [0x08, 0x10, 0x0C, 0x00, 0x00, 0x05, 0x0A, 0x00, 0x01]
                modbus_datas.extend(list(struct.pack('>h', self._gripper_param.speed)))
                modbus_datas.extend(list(struct.pack('>h', self._gripper_param.force)))
                modbus_datas.extend(list(struct.pack('>i', grippos)))
                self.real_arm.getset_tgpio_modbus_data(modbus_datas)
            elif self._gripper_type == GripperType.BioGripperG2:
                grippos = self._gripper_param.get_grippos(gripper_norm)
                grippos = int(grippos * 3.7342 - 265.13)
                modbus_datas = [0x08, 0x10, 0x0C, 0x00, 0x00, 0x05, 0x0A, 0x00, 0x01]
                modbus_datas.extend(list(struct.pack('>h', self._gripper_param.speed)))
                modbus_datas.extend(list(struct.pack('>h', self._gripper_param.force)))
                modbus_datas.extend(list(struct.pack('>i', grippos)))
                self.real_arm.getset_tgpio_modbus_data(modbus_datas)
            elif self._gripper_type == GripperType.PikaGripper:
                grippos = self._gripper_param.get_grippos(gripper_norm)
                self.pika_gripper.set_gripper_distance(grippos)
            elif self._gripper_type == GripperType.RobotiqGripper:
                grippos = self._gripper_param.get_grippos(gripper_norm)
                modbus_datas = [0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06, 0x09, 0x00, 0x00, grippos, self._gripper_param.speed, self._gripper_param.force]
                self.real_arm.getset_tgpio_modbus_data(modbus_datas)
                # self.real_arm.robotiq_set_position(
                #     grippos, speed=self._gripper_param.speed, force=self._gripper_param.force,
                #     wait=False, wait_motion=False,
                # )

        self.logs["write_pos_dt_s"] = time.perf_counter() - before_write_t
        return action

    def print_logs(self) -> None:
        pass

    def disconnect(self) -> None:
        self.report_stop_event.set()
        try:
            with ExitStack() as cleanup:
                for camera in self.cameras.values():
                    if camera.is_connected:
                        cleanup.callback(camera.disconnect)
                if self._use_rt_report and self.is_alive():
                    cleanup.callback(self.join)
                if self.real_arm is not None:
                    cleanup.callback(self.real_arm.disconnect)
                    if self.real_arm.connected:
                        try:
                            self._require_setup_status(self.real_arm.set_state(4), "stop controller")
                        finally:
                            self.real_arm.set_mode(0)
        finally:
            self._is_connected = False
            if self._arm_lock is not None:
                os.close(self._arm_lock)
                self._arm_lock = None

    @property
    def is_calibrated(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        return self._is_calibrated

    @property
    def is_connected(self) -> bool:
        """Whether the robot is currently calibrated or not. Should be always `True` if not applicable"""
        return self._is_connected

    def run(self):
        import socket

        def receive_exact(sock, length):
            data = bytearray()
            while len(data) < length and not self.report_stop_event.is_set():
                chunk = sock.recv(min(length - len(data), 4096))
                if not chunk:
                    raise ConnectionError("xArm closed the real-time feedback socket.")
                data.extend(chunk)
            return data if len(data) == length else None

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.settimeout(1)
                sock.connect((self.config.robot_ip, 30000))
                while not self.report_stop_event.is_set():
                    header = receive_exact(sock, 4)
                    if header is None:
                        break
                    size = convert.bytes_to_u32(header)
                    if size < 520:
                        raise ConnectionError(f"xArm real-time report is too short ({size} bytes).")
                    payload = receive_exact(sock, size - len(header))
                    if payload is None:
                        break
                    data = header + payload
                    received = time.monotonic_ns()
                    with self._update_lock:
                        self.rt_actual_joint_pos = convert.bytes_to_fp32s(data[116:144], 7)
                        self.rt_actual_joint_speed = convert.bytes_to_fp32s(data[144:172], 7)
                        self.rt_cmd_tcp_pose = convert.bytes_to_fp32s(data[424:448], 6)
                        self.rt_cmd_tcp_vel = convert.bytes_to_fp32s(data[448:472], 6)
                        self.rt_actual_tcp_pose = convert.bytes_to_fp32s(data[472:496], 6)
                        self.rt_actual_tcp_speed = convert.bytes_to_fp32s(data[496:520], 6)
                        self.rt_receive_ns = received
                        self._rt_report_normal = True
        except OSError as exc:
            if not self.report_stop_event.is_set():
                logging.warning("xArm real-time feedback stopped: %s", exc)
        finally:
            with self._update_lock:
                self._rt_report_normal = False
                self.rt_receive_ns = None
                self._rt_observation_ns = None
