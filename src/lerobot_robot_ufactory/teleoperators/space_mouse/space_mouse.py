#!/usr/bin/env python

import socket
import time
from pathlib import Path
from threading import Event, Thread
from typing import Any

import cv2
import numpy as np
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..base_teleop import UFBaseTeleop
from .space_mouse_config import SpaceMouseTeleopConfig


POSE_KEYS = ("pose.x", "pose.y", "pose.z", "pose.rx", "pose.ry", "pose.rz")


class SpaceMouseTeleop(UFBaseTeleop):
    config_class = SpaceMouseTeleopConfig
    name = "Space Mouse Teleop For xArm"

    def __init__(self, config: SpaceMouseTeleopConfig):
        super().__init__(config)
        self.deadzone = np.broadcast_to(np.asarray(config.deadzone, dtype=float), (6,))
        self.motion_event = None
        self.button_state = {0: False, 1: False}
        self.stop_event = Event()
        self._reader = None
        self._is_connected = False
        self._error = None
        self._enabled = False
        self._feedback = None
        self._gripper_target = 0.0
        self._last_motion_time = 0.0
        self._last_action_time = 0.0
        # Preserve the existing spnav -> robot-base axis mapping.
        self.tx_zup_spnav = np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]], dtype=float)

    @property
    def action_features(self) -> dict:
        features = dict.fromkeys(POSE_KEYS, float)
        if self.config.use_gripper:
            features["gripper.pos"] = float
        return features

    @property
    def feedback_features(self) -> dict:
        return self.action_features

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = False) -> None:
        if self._is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")
        # spnav's socket remains open when USB is unplugged; watch the actual device too.
        devices = [p.resolve() for p in Path("/sys/class/hidraw").glob("*/device")
                   if "3dconnexion" in (p / "uevent").read_text().lower()]
        if len(devices) != 1:
            raise ConnectionError("Connect exactly one 3Dconnexion SpaceMouse to this workstation.")
        import spnav

        spnav.spnav_open()  # Fail synchronously, before the robot is initialized.
        self._device_path = devices[0]
        self._socket = socket.fromfd(spnav.spnav_fd(), socket.AF_UNIX, socket.SOCK_STREAM)
        self.stop_event.clear()
        self._error = None
        self.motion_event = None
        self.button_state = {0: False, 1: False}
        self._enabled = False
        self._is_connected = True
        self._reader = Thread(target=self.run, daemon=True)
        self._reader.start()
        super().connect(calibrate)

    def disconnect(self):
        self._enabled = False
        self.stop_event.set()
        if self._reader is not None:
            self._reader.join(timeout=2)
        self._is_connected = False
        super().disconnect()

    def run(self):
        import spnav

        try:
            while not self.stop_event.is_set():
                if not self._device_path.exists():
                    raise ConnectionError("SpaceMouse USB disconnected; restart after reconnecting it.")
                try:
                    if self._socket.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b"":
                        raise ConnectionError("spacenavd disconnected.")
                except BlockingIOError:
                    pass
                event = spnav.spnav_poll_event()
                if isinstance(event, spnav.SpnavMotionEvent):
                    self.motion_event = event
                    self._last_motion_time = time.monotonic()
                elif isinstance(event, spnav.SpnavButtonEvent):
                    self.button_state[event.bnum] = bool(event.press)
                else:
                    self.stop_event.wait(0.005)
        except Exception as exc:
            self._error = exc
        finally:
            self._is_connected = False
            self.motion_event = None
            self.button_state = {0: False, 1: False}
            self._socket.close()
            spnav.spnav_close()

    def get_motion_state(self):
        event = self.motion_event
        if event is None or time.monotonic() - self._last_motion_time > self.config.input_timeout_s:
            return np.zeros(6)
        state = np.clip(np.array(event.translation + event.rotation) / self.config.max_value, -1, 1)
        state[np.abs(state) <= self.deadzone] = 0
        return state

    def get_motion_state_transformed(self):
        state = self.get_motion_state()
        return np.concatenate((self.tx_zup_spnav @ state[:3], self.tx_zup_spnav @ state[3:]))

    def is_button_pressed(self, button_id):
        return self.button_state.get(button_id, False)

    def set_teleop_enabled(self, enabled: bool, obs=None):
        if enabled:
            if obs is None:
                raise ValueError("SpaceMouse start requires the current robot observation.")
            self.send_feedback(obs)
            if self.config.use_gripper:
                self._gripper_target = float(obs["gripper.pos"])
        self._enabled = enabled
        self._last_action_time = time.monotonic()
        self.motion_event = None
        self.button_state = {0: False, 1: False}

    def send_feedback(self, feedback: dict[str, float]) -> None:
        self._feedback = {key: float(feedback[key]) for key in self.action_features}
        if not all(np.isfinite(value) for value in self._feedback.values()):
            raise ValueError("SpaceMouse requires finite Cartesian robot feedback.")

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"SpaceMouse disconnected: {self._error or 'not connected'}") from self._error
        if self._feedback is None:
            raise RuntimeError("Provide Cartesian feedback before requesting a SpaceMouse action.")
        action = self._feedback.copy()
        now = time.monotonic()
        dt = min(max(now - self._last_action_time, 0), 0.1)
        self._last_action_time = now
        if not self._enabled:
            return action
        state = self.get_motion_state_transformed()
        # Bound vector speed, including diagonal motions; never accumulate an unreachable target.
        translation = state[:3] / max(1.0, np.linalg.norm(state[:3]))
        rotation = state[3:] / max(1.0, np.linalg.norm(state[3:]))
        for key, delta in zip(POSE_KEYS[:3], translation * self.config.max_pos_speed * dt, strict=True):
            action[key] += float(delta)
        if np.any(rotation):
            current = cv2.Rodrigues(np.array([action[key] for key in POSE_KEYS[3:]]))[0]
            increment = cv2.Rodrigues(rotation * np.deg2rad(self.config.max_rot_speed) * dt)[0]
            # Left multiplication applies rotation about the fixed robot-base axes.
            target = cv2.Rodrigues(increment @ current)[0].ravel()
            action.update(zip(POSE_KEYS[3:], map(float, target), strict=True))
        if self.config.use_gripper:
            direction = int(self.is_button_pressed(1)) - int(self.is_button_pressed(0))
            self._gripper_target = float(np.clip(
                self._gripper_target + direction * self.config.gripper_speed * dt, 0, 1
            ))
            action["gripper.pos"] = self._gripper_target
        return action
