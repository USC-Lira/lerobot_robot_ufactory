"""SpaceMouse control math and recording regressions; no robot connections."""

import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from lerobot.utils.errors import DeviceNotConnectedError

from lerobot_robot_ufactory.scripts import uf_lerobot_record
from lerobot_robot_ufactory.teleoperators.space_mouse import SpaceMouseTeleop, SpaceMouseTeleopConfig

module = importlib.import_module("lerobot_robot_ufactory.teleoperators.space_mouse.space_mouse")
KEYS = module.POSE_KEYS


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def observation():
    return dict(zip(KEYS, (300.0, 0.0, 400.0, 0.2, -0.3, 1.0), strict=True)) | {"gripper.pos": 0.3}


def connected(clock):
    teleop = SpaceMouseTeleop(SpaceMouseTeleopConfig(use_gripper=True))
    teleop._is_connected = True
    teleop.set_teleop_enabled(True, observation())
    return teleop


def test_all_six_input_axes_and_deadzone(clock):
    teleop = connected(clock)
    for axis in range(6):
        raw = [0] * 6
        raw[axis] = 300
        teleop.motion_event = SimpleNamespace(translation=tuple(raw[:3]), rotation=tuple(raw[3:]))
        teleop._last_motion_time = clock.now
        assert np.linalg.norm(teleop.get_motion_state_transformed()) == pytest.approx(1)
    teleop.motion_event = SimpleNamespace(translation=(10, -10, 0), rotation=(0, 0, 0))
    assert not teleop.get_motion_state().any()
    clock.now += 1
    assert not teleop.get_motion_state().any()


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_translation_and_gripper_speed_do_not_depend_on_fps(clock, fps):
    teleop = connected(clock)
    teleop.get_motion_state_transformed = lambda: np.array([1, 0, 0, 0, 0, 0])
    teleop.button_state[1] = True
    obs = observation()
    for _ in range(fps):
        clock.now += 1 / fps
        teleop.send_feedback(obs)
        obs = teleop.get_action()
    assert obs["pose.x"] == pytest.approx(350)
    assert obs["gripper.pos"] == pytest.approx(0.8)


def test_rotation_composes_in_base_frame_and_bounds_diagonal_speed(clock):
    teleop = connected(clock)
    teleop.get_motion_state_transformed = lambda: np.array([1, 1, 1, 1, 0, 0])
    clock.now += 0.05
    act = teleop.get_action()
    obs = observation()
    assert np.linalg.norm([act[k] - obs[k] for k in KEYS[:3]]) == pytest.approx(2.5)
    before = cv2.Rodrigues(np.array([obs[k] for k in KEYS[3:]]))[0]
    after = cv2.Rodrigues(np.array([act[k] for k in KEYS[3:]]))[0]
    increment = cv2.Rodrigues(after @ before.T)[0].ravel()
    assert increment == pytest.approx([math.radians(15) * 0.05, 0, 0], abs=1e-8)


def test_release_pause_resume_and_lag_do_not_accumulate_targets(clock):
    teleop = connected(clock)
    teleop.get_motion_state_transformed = lambda: np.array([1, 0, 0, 0, 0, 0])
    clock.now += 0.05
    teleop.get_action()
    clock.now += 0.05
    assert teleop.get_action()["pose.x"] == pytest.approx(302.5)
    teleop.set_teleop_enabled(False)
    clock.now += 100
    assert teleop.get_action() == observation()
    teleop.get_motion_state_transformed = lambda: np.zeros(6)
    teleop.set_teleop_enabled(True, observation())
    assert teleop.get_action() == observation()
    teleop.button_state[1] = True
    clock.now += 10
    assert teleop.get_action()["gripper.pos"] == pytest.approx(0.35)
    teleop.button_state[1] = False
    clock.now += 0.1
    assert teleop.get_action()["gripper.pos"] == pytest.approx(0.35)


def test_gripper_limits_and_opposing_buttons(clock):
    teleop = connected(clock)
    teleop._gripper_target = 0.99
    teleop.button_state[1] = True
    clock.now += 0.1
    assert teleop.get_action()["gripper.pos"] == 1
    teleop.button_state[0] = True
    clock.now += 0.1
    assert teleop.get_action()["gripper.pos"] == 1
    teleop.button_state[1] = False
    teleop._gripper_target = 0.01
    clock.now += 0.1
    assert teleop.get_action()["gripper.pos"] == 0


@pytest.mark.parametrize("usb_present", [False, True])
def test_usb_or_daemon_disconnect_clears_input_and_rejects_commands(clock, monkeypatch, usb_present):
    import spnav

    teleop = connected(clock)
    teleop._device_path = Mock(exists=lambda: usb_present)
    teleop._socket = Mock()
    teleop._socket.recv.return_value = b""
    monkeypatch.setattr(spnav, "spnav_close", Mock())
    teleop.button_state[1] = True
    teleop.run()
    assert not teleop.is_connected and not any(teleop.button_state.values())
    assert teleop.motion_event is None
    with pytest.raises(DeviceNotConnectedError, match="disconnected"):
        teleop.get_action()
    teleop._socket.close.assert_called_once()


def test_real_record_and_resume_with_cartesian_actions(monkeypatch, tmp_path):
    from test_liralab_gello import config

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = config(monkeypatch, "xarm7_216_spacemouse.yaml", uf_lerobot_record)
    cfg.dataset.root = tmp_path / "spacemouse"
    cfg.dataset.fps = 10
    cfg.dataset.episode_time_s = 0.15
    cfg.dataset.num_episodes = 1
    cfg.dataset.num_image_writer_processes = 0
    cfg.dataset.num_image_writer_threads_per_camera = 1
    cfg.dataset.encoder_threads = 1
    cfg.dataset.rgb_encoder.vcodec = "libsvtav1"
    cfg.display_data = False
    teleop = SpaceMouseTeleop(cfg.teleop)
    monkeypatch.setattr(teleop, "connect", lambda: setattr(teleop, "_is_connected", True))

    class Robot:
        name = "simulated_spacemouse_xarm7"
        robot_type = name
        cameras = {"front": object(), "overhead": object()}
        action_features = teleop.action_features
        observation_features = {**action_features, "front": (64, 64, 3), "overhead": (64, 64, 3)}
        is_connected = False
        sent = 0

        def connect(self):
            self.is_connected = True

        def configure(self):
            raise AssertionError("Starting an episode must not reinitialize/open the gripper")

        def get_observation(self):
            return observation() | {
                "front": np.full((64, 64, 3), 64, dtype=np.uint8),
                "overhead": np.full((64, 64, 3), 128, dtype=np.uint8),
            }

        def send_action(self, action):
            assert set(action) == set(self.action_features)
            assert action == observation()
            self.sent += 1
            return action

        def disconnect(self):
            self.is_connected = False

    robot = Robot()
    monkeypatch.setattr(uf_lerobot_record, "make_robot_from_config", lambda cfg: robot)
    monkeypatch.setattr(uf_lerobot_record, "make_teleoperator_from_config", lambda cfg: teleop)

    def start(kb_state, **kwargs):
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start)
    first = uf_lerobot_record.record(cfg)
    first_frames = first.num_frames
    first_frames = first.num_frames
    cfg.resume = True
    second = uf_lerobot_record.record(cfg)
    assert second.num_episodes == 2 and second.num_frames > first_frames
    assert robot.sent >= 2 and not robot.is_connected and not teleop.is_connected
    assert len(list(Path(cfg.dataset.root).glob("videos/**/*.mp4"))) >= 2
