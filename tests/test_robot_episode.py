"""Exercise the normal episode lifecycle with synthetic inputs and real files."""

import importlib
import json
import os
import signal
import shutil
import struct
import time
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, repeat
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import av
import h5py
import numpy as np
import pytest
import yaml
from xarm.x3.code import APIState

from lerobot_robot_ufactory.robots.uf_robot import UFRobot
from lerobot_robot_ufactory.scripts import uf_lerobot_record
from lerobot_robot_ufactory.scripts._uf_lerobot import episode_rgb
from lerobot_robot_ufactory.scripts._uf_lerobot.episode import (
    camera_setup, controller_calibration, create_session, validate_episode, validate_profile, xarm_requirements,
)
from lerobot_robot_ufactory.scripts._uf_lerobot.setup_config import load_setups, match_setup
from lerobot_robot_ufactory.teleoperators.gello_teleop import GelloTeleop
from lerobot_robot_ufactory.teleoperators.space_mouse import SpaceMouseTeleop

from test_liralab_gello import config


class SimulatedCameras(episode_rgb.CameraRig):
    def _read(self, spec):
        clock = {"mapping": "simulated"} if spec["fps"] == 30 else None
        descriptor = episode_rgb.describe_camera(spec, spec["intrinsics"], clock, "SKIPPED")
        with self.lock:
            self.descriptions[spec["id"]] = (*descriptor, clock)
        values = SimpleNamespace(get_data=lambda: np.full((48, 64, 3), 160, dtype=np.uint8))
        if spec["fps"] == 15:
            # A camera can become ready before its first usable episode frame.
            self.stop.wait(.14)
        frame = 0
        period = 1 / spec["fps"]
        next_frame = time.monotonic()
        while not self.stop.is_set():
            self._publish(spec["id"], time.monotonic_ns(), frame, values,
                          uses_capture_time=(frame % 2 == 0 and spec["fps"] == 30))
            frame += 2 if frame == 4 else 1
            next_frame += period
            self.stop.wait(max(0, next_frame - time.monotonic()))


SETUPS = Path(__file__).resolve().parents[1] / "config/liralab/setups"


def lab_setup(*arms):
    """The setup file the recorder picks for these (arm ID, address) pairs."""
    if len(arms) == 1:
        (arm_id, address), = arms
        robot = {"type": "uf::robot", "id": arm_id, "robot_ip": address}
    else:
        robot = {"type": "uf::multiple_robot",
                 "robots": {arm_id: {"id": arm_id, "robot_ip": address} for arm_id, address in arms}}
    return match_setup(robot, load_setups(SETUPS))


RIGHT = lab_setup(("arm216", "192.168.1.216"))
CAMERA_IDS = {camera["serial"]: camera_id for camera_id, camera in RIGHT["cameras"].items()}


def unmeasured(setup):
    return {robot_id: {"status": "unavailable", "reason": "robot-camera calibration not measured in this test"}
            for robot_id in setup["robots"]}


def collection(root, reference_serial="035622251296", setup=RIGHT, robot_camera=None):
    specs = [
        {
            "id": camera_id, "role": "external", "serial": serial, "fps": fps, "calibration_id": "mock",
            "reference_serial": reference_serial,
            "intrinsics": {"image_size": [64, 48], "fx": 50.0, "fy": 50.0,
                           "cx": 32.0, "cy": 24.0, "coeffs": [0.0] * 5,
                           "distortion_model": "none"},
            "transform": np.eye(4).tolist(),
        }
        for (serial, camera_id), fps in zip(list(CAMERA_IDS.items())[1:3], [15, 30], strict=True)
    ]
    return {"root": str(root), "cameras": specs, "board_status": "SKIPPED", "setup": setup,
            "robot_camera": robot_camera or unmeasured(setup)}


def simulated_arm(monkeypatch, robot, *, rejected=False):
    """A mock xArm controller behind a real UFRobot: connect, observe and command without hardware."""
    pose = [300, 0, 400, 0, 0, np.pi / 2]
    arm = Mock(
        error_code=0, mode=6, sn="test-arm", default_is_radian=False,
        version_number=(2, 5, 0), _arm=SimpleNamespace(reported=True, _is_first_report=False),
        tcp_offset=[1, 2, 30, 90, 0, 0],
        world_offset=[-10, 20, 0, 0, 0, -90],
        get_joint_states=Mock(return_value=(0, [[0.2] * 7, [0.0] * 7, [0.0] * 7])),
        get_state=Mock(side_effect=chain([(0, 1)], repeat((0, 2)))), get_cmdnum=Mock(return_value=(0, 0)),
        get_position_aa=Mock(return_value=(0, pose)),
        get_gripper_position=Mock(return_value=(0, 600)),
        set_servo_angle=Mock(return_value=0),
        set_position_aa=Mock(return_value=0),
        getset_tgpio_modbus_data=Mock(side_effect=lambda packet: (0, packet[:6])),
    )
    if rejected:
        def joint_response():
            # Each trial sends up to seven steps. Reject just the fifth command.
            for response in [0, 0, 0, 0, APIState.JOINT_LIMIT]:
                yield response
            while True:
                yield 0
        arm.set_servo_angle.side_effect = joint_response()

    def connect(*args, **kwargs):
        robot._is_connected = True
        robot.real_arm = arm
        robot._rt_report_normal = True
        robot.rt_actual_tcp_pose = pose
        robot.rt_actual_tcp_speed = [0.0] * 6
        robot.rt_actual_joint_pos = [0.2] * 7
        robot.rt_actual_joint_speed = [0.0] * 7

    def refresh_rt_state():
        robot.rt_receive_ns = time.monotonic_ns()
        return read_observation()

    read_observation = robot.get_observation
    monkeypatch.setattr(robot, "get_observation", refresh_rt_state)
    monkeypatch.setattr(robot, "connect", connect)
    monkeypatch.setattr(robot, "configure", Mock())
    return arm


def simulated_gello(monkeypatch, teleop):
    teleop.gello_agent = SimpleNamespace(_robot=SimpleNamespace(
        _joint_offsets=np.arange(8, dtype=float), gripper_open_close=(1.0, 0.5),
    ))
    monkeypatch.setattr(teleop, "set_teleop_enabled", Mock())
    monkeypatch.setattr(
        teleop, "get_action",
        lambda: {f"J{i}.pos": 0.2 for i in range(1, 8)} | {"gripper.pos": 1.25},
    )


@pytest.fixture
def hardware(monkeypatch, tmp_path):
    def setup(controller, *, rejected=False, empty_cameras=(), num_episodes=1,
              reference_serial="035622251296", robot_camera=None):
        is_gello = controller == "gello"
        profile = f"xarm7_216_{controller}.yaml"
        cfg = config(monkeypatch, profile, uf_lerobot_record)
        cfg.dataset.fps = 15
        cfg.dataset.episode_time_s = .45
        cfg.dataset.num_episodes = num_episodes
        cfg.display_data = False
        (tmp_path / "collection").mkdir()  # Created once by the lab administrator.
        archive = collection(tmp_path / "collection", reference_serial, robot_camera=robot_camera)

        robot = UFRobot(replace(cfg.robot, cameras={}))
        arm = simulated_arm(monkeypatch, robot, rejected=rejected)
        if is_gello:
            teleop = GelloTeleop(cfg.teleop)
            simulated_gello(monkeypatch, teleop)
        else:
            teleop = SpaceMouseTeleop(cfg.teleop)
        monkeypatch.setattr(teleop, "connect", lambda: setattr(teleop, "_is_connected", True))
        monkeypatch.setattr(teleop, "disconnect", lambda: setattr(teleop, "_is_connected", False))
        monkeypatch.setattr(uf_lerobot_record, "make_robot_from_config", lambda cfg: robot)
        monkeypatch.setattr(uf_lerobot_record, "make_teleoperator_from_config", lambda cfg: teleop)
        class RecordingCameras(SimulatedCameras):
            def _publish(self, camera_id, *args, **kwargs):
                if camera_id not in empty_cameras:
                    super()._publish(camera_id, *args, **kwargs)

        monkeypatch.setattr(episode_rgb, "CameraRig", RecordingCameras)

        def start(kb_state, **kwargs):
            kb_state.set_event("recorded", True)
            return Mock(), kb_state

        monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start)

        def run(answers):
            scripted = iter(answers)
            monkeypatch.setattr("builtins.input", lambda prompt: next(scripted))
            uf_lerobot_record.record(cfg, collection=archive)

        return run, arm, tmp_path / "collection"

    return setup


@pytest.mark.parametrize("controller", ["gello", "spacemouse"])
def test_portable_episode_through_record_loop(hardware, tmp_path, controller):
    run, arm, root = hardware(controller)
    run(["n", "Zoë", "n", "Move cup", "Lift the blue cup", "success", "y"])
    session_folder, = root.glob("liralab_xarm7_right__*")
    episode_dir, = (session_folder / "episodes").iterdir()
    metadata = json.loads((episode_dir / "metadata.json").read_text())
    assert metadata["task"]["instruction"] == "Lift the blue cup"
    assert metadata["user_name"] == "Zoë"
    assert metadata["num_timesteps"] >= 3
    robot = metadata["robots"]["robot_0"]
    assert robot["configuration"]["startup_joint_positions_deg"] is None
    assert robot["configuration"]["joint_count"] == 7
    assert robot["calibration"]["tcp_offset"]["translation_m"] == pytest.approx([0.001, 0.002, 0.03])
    assert robot["calibration"]["tcp_offset"]["rotation_rpy_rad"] == pytest.approx([np.pi / 2, 0, 0])
    assert robot["calibration"]["world_offset"]["translation_m"] == pytest.approx([-0.01, 0.02, 0])
    assert robot["calibration"]["world_offset"]["rotation_rpy_rad"] == pytest.approx([0, 0, -np.pi / 2])
    operator = robot["teleoperator_configuration"]
    if controller == "gello":
        assert operator["joint_signs"] == [1] * 7
        assert operator["leader_joint_zero_offsets_rad"] == list(range(7))
        assert operator["gripper_open_close_rad"] == [1.0, 0.5]
    else:
        assert operator["max_translation_speed_mm_s"] == 50
        assert operator["max_rotation_speed_deg_s"] == 15
        assert np.asarray(operator["input_to_robot_base_axis_mapping"]).shape == (3, 3)
    fast_camera = metadata["cameras"]["external_2"]
    assert fast_camera["modalities"]["rgb"]["nominal_rate_hz"] == 30
    assert fast_camera["dropped_frames"]["device_counter_gaps"] == 1
    assert metadata["cameras"]["external_1"]["recording_timing"]["gaps_over_1_5_frame_periods"] > 0
    portable = tmp_path / episode_dir.name
    shutil.copytree(episode_dir, portable)
    validate_episode(portable)
    with h5py.File(portable / "trajectory.h5") as h5:
        steps = h5["steps/timestamp_ns"][:]
        frames = h5["cameras/external_2/rgb/timestamp_ns"][:]
        assert len(frames) > len(steps)
        assert set(h5["cameras/external_2/rgb/timestamp_source"][:]) == {0, 1}
        assert h5["steps/cameras/external_1/rgb/frame_index"][0] == -1
        if controller == "gello":
            arm.set_servo_angle.assert_called()
            assert np.allclose(h5["action/arm/joint_position/value"][:], 0.2)
            assert np.allclose(h5["action/gripper/gripper_position/value"][:], 1.0)
        else:
            arm.set_position_aa.assert_called()
            assert np.allclose(h5["action/arm/ee_pose/value"][0],
                               [0.3, 0, 0.4, 0, 0, np.sqrt(0.5), np.sqrt(0.5)])
            assert np.allclose(h5["observation/arm/joint_position/value"][0], 0.2)


def test_keeps_failed_trial_after_discard(hardware):
    run, _, root = hardware("gello", rejected=True)
    # Discard the trial whose final controller command was rejected. The retry
    # in the same session should reuse the free number and keep the failed trial.
    run(["n", "Collector", "n", "Task", "Instructions", "fail", "no", "fail", "yes"])
    episode_dir, = root.glob("*/episodes/episode_*")
    assert episode_dir.name == "episode_000000"
    assert json.loads((episode_dir / "metadata.json").read_text())["outcome"] == "fail"
    validate_episode(episode_dir)


def test_rejected_command_keeps_submitted_target_but_invalidates_source(hardware):
    run, _, root = hardware("gello", rejected=True)
    run(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    episode_dir, = root.glob("*/episodes/episode_*")
    with h5py.File(episode_dir / "trajectory.h5") as h5:
        action = h5["action/arm/joint_position"]
        source = h5["annotation/arm/control_source"]
        assert not bool(action["valid"][-1])
        assert action["timestamp_ns"][-1] >= 0
        assert np.array_equal(action["timestamp_ns"][:], source["timestamp_ns"][:])
        assert np.array_equal(action["valid"][:], source["valid"][:])


def test_first_rejected_command_can_be_kept_without_any_rgb(hardware):
    run, arm, root = hardware("gello", empty_cameras=("external_1", "external_2"))
    arm.mode = 0
    arm.set_servo_angle.return_value = APIState.JOINT_LIMIT
    run(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["outcome"] == "fail" and metadata["num_timesteps"] == 1
    assert metadata["cameras"] == {}
    assert set(metadata["missing_rgb"]) == {"external_1", "external_2"}
    assert not list((folder / "videos").iterdir())
    validate_episode(folder)
    with h5py.File(folder / "trajectory.h5") as h5:
        assert "cameras" not in h5
        assert not bool(h5["action/arm/joint_position/valid"][0])
        assert h5["action/arm/joint_position/timestamp_ns"][0] >= 0


def test_collection_continues_after_an_immediately_rejected_trial(hardware):
    run, arm, root = hardware("gello", num_episodes=2)
    arm.mode = 0
    arm.set_mode.side_effect = lambda mode: setattr(arm, "mode", mode)
    arm.set_servo_angle.side_effect = chain([APIState.JOINT_LIMIT], repeat(0))
    run(["n", "Collector", "n", "Task", "Instructions", "", "yes", "success", "yes"])
    first, second = sorted(root.glob("*/episodes/*"))
    assert [first.name, second.name] == ["episode_000000", "episode_000001"]
    first_metadata, second_metadata = [
        json.loads((folder / "metadata.json").read_text()) for folder in (first, second)
    ]
    assert first_metadata["outcome"] == "fail" and first_metadata["num_timesteps"] == 1
    assert second_metadata["outcome"] == "success" and second_metadata["num_timesteps"] > 1
    assert first_metadata["session_id"] == second_metadata["session_id"]
    validate_episode(first)
    validate_episode(second)


def test_kept_failed_trial_preserves_the_cameras_that_recorded(hardware):
    run, _, root = hardware("spacemouse", empty_cameras=("external_1",))
    run(["n", "Collector", "n", "Task", "Instructions", "fail", "yes"])
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert set(metadata["cameras"]) == {"external_2"}
    assert metadata["missing_rgb"]["external_1"]["reason"] == "no_frames_before_stop"
    assert sorted(path.name for path in (folder / "videos").iterdir()) == ["external_2.mp4"]
    validate_episode(folder)


@pytest.mark.parametrize("controller", ["gello", "spacemouse"])
def test_right_profile_rejects_left_robot_address(controller):
    path = Path(__file__).parents[1] / "config/liralab" / f"xarm7_216_{controller}.yaml"
    profile = yaml.safe_load(path.read_text())
    validate_profile(profile, RIGHT)
    profile["robot"]["robot_ip"] = "192.168.1.239"
    with pytest.raises(ValueError, match="do not match setup liralab_xarm7_right"):
        validate_profile(profile, RIGHT)
    with pytest.raises(ValueError, match="No setup file describes exactly these arms: arm216 at 192.168.1.239"):
        match_setup(profile["robot"], load_setups(SETUPS))


def test_live_collection_checks_identity_before_constructing_devices(monkeypatch, tmp_path):
    cfg = config(monkeypatch, "xarm7_216_gello.yaml", uf_lerobot_record)
    cfg.robot.robot_ip = "192.168.1.239"
    factory = Mock()
    monkeypatch.setattr(uf_lerobot_record, "make_robot_from_config", factory)
    with pytest.raises(ValueError, match="do not match setup"):
        uf_lerobot_record.record(cfg, collection=collection(tmp_path))
    factory.assert_not_called()


def test_calibration_distinguishes_unavailable_offsets_from_zero():
    arm = SimpleNamespace(
        _arm=SimpleNamespace(reported=True, _is_first_report=True),
        version_number=(1, 2, 11), default_is_radian=True,
        tcp_offset=[0, 0, 0, 0.25, 0, 0], world_offset=[0] * 6,
    )
    assert controller_calibration(arm) == {
        "tcp_offset": {"status": "unavailable"}, "world_offset": {"status": "unavailable"},
    }
    arm._arm._is_first_report = False
    snapshot = controller_calibration(arm)
    assert snapshot["tcp_offset"]["rotation_rpy_rad"] == [0.25, 0, 0]
    assert snapshot["world_offset"] == {"status": "unavailable"}


@pytest.mark.parametrize("keyboard_interrupt", [False, True], ids=["escape", "interrupt"])
def test_cancellation_stops_controller_before_video_drain(hardware, monkeypatch, keyboard_interrupt):
    run, arm, root = hardware("gello")
    start = uf_lerobot_record.register_keyboard_controls

    def start_with_cancellation(kb_state, **kwargs):
        def cancel(**_kwargs):
            if keyboard_interrupt:
                raise KeyboardInterrupt
            kb_state.set_event("exit")
            return APIState.NORMAL

        arm.set_servo_angle.side_effect = cancel
        return start(kb_state, **kwargs)

    capture = episode_rgb.CameraRig.capture

    @contextmanager
    def capture_with_cleanup_check(cameras, episode):
        with capture(cameras, episode) as videos:
            try:
                yield videos
            finally:
                arm.set_state.assert_any_call(4)
                arm.disconnect.assert_called_once()

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start_with_cancellation)
    monkeypatch.setattr(episode_rgb.CameraRig, "capture", capture_with_cleanup_check)
    if keyboard_interrupt:
        with pytest.raises(KeyboardInterrupt):
            run(["n", "Collector", "n", "Task", "Instructions"])
    else:
        # Esc stops the arm first, then asks about the trial and ends the run normally.
        run(["n", "Collector", "n", "Task", "Instructions", "fail", "no"])
    assert list(root.glob("*/episodes/*")) == []
    assert not list(root.glob("liralab_xarm7_right__*"))  # Nothing kept: no empty session folder.


def test_sessions_reuse_registry_ids(monkeypatch, tmp_path):
    answers = iter(["n", "Zoë", "n", "Task", "Instructions", "1", "1"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    _, first = create_session(tmp_path, "liralab_xarm7_right")
    _, second = create_session(tmp_path, "liralab_xarm7_right")
    assert first["user_id"] == second["user_id"] and first["task_id"] == second["task_id"]
    assert first["session_id"] != second["session_id"]
    assert first["setup_id"] == second["setup_id"]


def test_uncalibrated_camera_has_clear_error():
    with pytest.raises(ValueError, match=r"Camera 5 .*no supported .* calibration"):
        camera_setup([{"serial": "unknown_serial", "backend": "realsense", "number": 5}], "test",
                     {"cameras": {}}, RIGHT)


def test_global_time_mapping_and_invalid_domain():
    frame = Mock(get_timestamp=Mock(return_value=10_000.0), get_frame_timestamp_domain=Mock(return_value="global"))
    assert episode_rgb.mapped_realsense_time(frame, 9_000_000_000, 1_010_000_000, "global") == 1_000_000_000
    assert episode_rgb.mapped_realsense_time(frame, 9_000_000_000, 1_010_000_000, "local_clock") is None
    assert episode_rgb.mapped_realsense_time(frame, 9_000_000_000, 2_010_000_000, "global") is None


def test_uses_receipt_time_when_capture_clock_is_unavailable_or_reverses():
    select = episode_rgb.select_frame_time
    assert select(100, 105, 20, 90, 20) == (100, True)
    assert select(None, 108, 20, 100, 20) == (108, False)
    assert select(107, 110, 20, 108, 20) == (110, False)
    assert select(109, 112, 10_000_000, 108, 20) == (112, False)
    assert select(111, 114, 20, 110, 20) == (111, True)


@pytest.mark.parametrize("cancel_at", ["starting", "reading_state", "switching_mode"])
def test_escape_prevents_pending_command(hardware, monkeypatch, cancel_at):
    record, arm, root = hardware("gello")
    keyboard_state = None

    def cancel():
        keyboard_state.set_event("exit", True)
        keyboard_state.set_event("exit_early", True)

    def start(kb_state, **kwargs):
        nonlocal keyboard_state
        keyboard_state = kb_state
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start)
    if cancel_at == "starting":
        monkeypatch.setattr(uf_lerobot_record, "time", SimpleNamespace(sleep=lambda _: cancel()))
    elif cancel_at == "reading_state":
        feedback = arm.get_joint_states.return_value

        def observations():
            yield feedback  # rebasing read before the episode
            cancel()
            yield feedback

        arm.get_joint_states.side_effect = observations()
    else:
        arm.set_mode.side_effect = lambda _: cancel()

    record(["n", "Collector", "n", "Task", "Instructions"])
    arm.set_servo_angle.assert_not_called()
    arm.getset_tgpio_modbus_data.assert_not_called()
    assert not list(root.glob("*/episodes/*"))


def test_stop_during_arm_command_keeps_step_without_followup_gripper(hardware, monkeypatch):
    record, arm, root = hardware("gello")
    keyboard_state = None

    def start(kb_state, **kwargs):
        nonlocal keyboard_state
        keyboard_state = kb_state
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    def send_joint_command(**kwargs):
        keyboard_state.set_event("exit_early", True)
        return 0

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start)
    arm.mode = 0
    arm.set_servo_angle.side_effect = send_joint_command
    record(["n", "Collector", "n", "Task", "Instructions", "fail", "yes"])
    arm.set_servo_angle.assert_called_once()
    arm.set_state.assert_any_call(4)
    arm.getset_tgpio_modbus_data.assert_not_called()
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["command_failures"] == []
    with h5py.File(folder / "trajectory.h5") as h5:
        assert h5["action/arm/joint_position/valid"][:].tolist() == [True]
        assert h5["action/gripper/gripper_position/valid"][:].tolist() == [False]


def test_keeps_failed_prefix_after_sdk_disconnect(hardware):
    record, arm, root = hardware("gello")

    def commands():
        yield from repeat(0, 4)
        raise ConnectionError("simulated disconnect")

    arm.set_servo_angle.side_effect = commands()
    with pytest.raises(ConnectionError, match="simulated disconnect"):
        record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])

    folder, = root.glob("*/episodes/*")
    assert folder.name == "episode_000000"
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["outcome"] == "fail" and metadata["num_timesteps"] == 5
    assert metadata["acquisition_error"]["message"] == "simulated disconnect"
    with h5py.File(folder / "trajectory.h5") as h5:
        action = h5["action/arm/joint_position"]
        assert action["valid"][:].tolist() == [True] * 4 + [False]
        assert action["timestamp_ns"][-1] >= 0


def test_keeps_failed_prefix_after_camera_disconnect(hardware, monkeypatch):
    record, arm, root = hardware("gello")
    rig_class = episode_rgb.CameraRig
    original_check = rig_class.check

    def check(rig):
        if arm.set_servo_angle.call_count == 4:
            with rig.lock:
                rig.errors["external_1"] = OSError("camera disconnected")
        original_check(rig)

    monkeypatch.setattr(rig_class, "check", check)
    with pytest.raises(ConnectionError, match="camera disconnected"):
        record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["outcome"] == "fail" and metadata["num_timesteps"] == 4
    assert metadata["acquisition_error"]["type"] == "ConnectionError"
    validate_episode(folder)


def test_reference_serial_and_native_joint_effort_are_saved(hardware):
    reference = "346222073068"
    record, arm, root = hardware("gello", reference_serial=reference)
    arm.get_joint_states.return_value = (0, [[0.25] * 7, [0.0] * 7, [0.7] * 7])
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["frames"]["camera_rig_reference"]["hardware_id"] == reference
    for transform in metadata["transforms"]:
        if transform["type"] == "static":
            assert transform["parent_frame"] == "camera_rig_reference"
    assert metadata["signals"]["observation/arm/joint_effort"]["units"] == "controller_native"
    with h5py.File(folder / "trajectory.h5") as h5:
        effort = h5["observation/arm/joint_effort"]
        assert np.all(effort["valid"][:])
        assert np.allclose(effort["value"][:], .7)
        assert np.array_equal(effort["timestamp_ns"][:], h5["observation/arm/joint_position/timestamp_ns"][:])


def test_camera_setup_keeps_reference_even_if_it_is_not_selected():
    reference = "346222073068"
    serial = "217222067304"
    calibrated = {"T_reference_from_camera": np.eye(4).tolist(), "factory_intrinsics": {"image_size": [1280, 720]}}
    archive = {"reference_serial": reference, "cameras": {serial: calibrated, reference: calibrated}}
    spec, = camera_setup(
        [{"serial": serial, "backend": "realsense", "fps": 15, "number": 2}], "test", archive, RIGHT,
    )
    assert spec["reference_serial"] == reference
    assert (spec["id"], spec["role"]) == ("external_1", "external")


def test_realtime_reader_handles_initial_eof(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="cartesian", robot_dof=7, gripper_type=0))
    sock = MagicMock()
    sock.__enter__.return_value = sock
    sock.recv.side_effect = [b"", AssertionError("retried an already closed socket")]
    monkeypatch.setattr("socket.socket", lambda *_: sock)
    robot.run()
    assert not robot._rt_report_normal
    sock.recv.assert_called_once_with(4)


def test_realtime_reader_clears_cached_feedback_on_timeout(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="cartesian", robot_dof=7, gripper_type=0))
    sock = MagicMock()
    sock.__enter__.return_value = sock

    def reads():
        yield b"\x00"
        yield struct.pack(">I", 520)[1:]
        yield bytes(516)
        assert robot._rt_report_normal
        assert robot.rt_receive_ns is not None
        raise TimeoutError("simulated timeout")

    sock.recv.side_effect = reads()
    monkeypatch.setattr("socket.socket", lambda *_: sock)
    robot.run()
    assert not robot._rt_report_normal
    assert robot.rt_receive_ns is None
    with pytest.raises(ConnectionError, match="unavailable or stale"):
        robot.get_observation()


def test_cartesian_action_rejects_stale_feedback_even_if_a_new_report_arrived():
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="cartesian", robot_dof=7, gripper_type=0))
    robot._is_connected = robot._rt_report_normal = True
    robot.real_arm = Mock(error_code=0)
    robot.rt_receive_ns = time.monotonic_ns()
    robot._rt_observation_ns = robot.rt_receive_ns - 200_000_000
    action = dict.fromkeys(robot.action_features, 0.0)
    with pytest.raises(ConnectionError, match="unavailable or stale"):
        robot.send_action(action)
    robot.real_arm.set_position_aa.assert_not_called()


def test_escape_during_gello_configuration_prevents_gripper_open(hardware, monkeypatch):
    record, arm, root = hardware("gello")
    robot = uf_lerobot_record.make_robot_from_config(None)
    monkeypatch.setattr(robot, "configure", UFRobot.configure.__get__(robot))
    arm.get_err_warn_code.return_value = (0, [0, 0])
    state = None

    def keyboard(kb_state, **kwargs):
        nonlocal state
        state = kb_state
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    def cancel_during_wait(_):
        state.set_event("exit", True)
        state.set_event("exit_early", True)

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", keyboard)
    robot_module = importlib.import_module("lerobot_robot_ufactory.robots.uf_robot.uf_robot")
    monkeypatch.setattr(robot_module, "time", SimpleNamespace(sleep=cancel_during_wait))
    record(["n", "Collector", "n", "Task", "Instructions"])
    arm.set_gripper_position.assert_not_called()
    arm.set_servo_angle.assert_not_called()
    assert not list(root.glob("*/episodes/*"))


def test_arm_rejection_prevents_followup_gripper_command(hardware):
    record, arm, root = hardware("gello")
    arm.mode = 0
    arm.set_servo_angle.return_value = APIState.JOINT_LIMIT
    record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    arm.getset_tgpio_modbus_data.assert_not_called()
    folder, = root.glob("*/episodes/*")
    with h5py.File(folder / "trajectory.h5") as trajectory:
        assert trajectory["action/gripper/gripper_position/timestamp_ns"][:].tolist() == [-1]


@pytest.mark.parametrize("status", [APIState.NOT_CONNECTED, APIState.NO_TCP, APIState.RES_TIMEOUT])
def test_sdk_disconnect_stops_devices_before_review(hardware, monkeypatch, status):
    record, arm, root = hardware("gello")
    arm.mode = 0
    arm.set_servo_angle.return_value = status
    original_review = uf_lerobot_record.review_episode

    def review_after_shutdown(**kwargs):
        assert kwargs["only_fail"] is True
        arm.set_state.assert_any_call(4)
        arm.disconnect.assert_called_once()
        return original_review(**kwargs)

    monkeypatch.setattr(uf_lerobot_record, "review_episode", review_after_shutdown)
    with pytest.raises(ConnectionError, match=f"SDK code {status}"):
        record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    arm.getset_tgpio_modbus_data.assert_not_called()
    folder, = root.glob("*/episodes/*")
    assert json.loads((folder / "metadata.json").read_text())["outcome"] == "fail"
    validate_episode(folder)


@pytest.mark.parametrize("stop_failure", [OSError("stop RPC failed"), APIState.RES_TIMEOUT])
def test_failed_stop_rpc_still_closes_all_robot_resources(monkeypatch, stop_failure):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="cartesian", robot_dof=7, gripper_type=0))
    robot._is_connected = True
    robot.real_arm = Mock(connected=True)
    if isinstance(stop_failure, OSError):
        robot.real_arm.set_state.side_effect = stop_failure
        expected_message = str(stop_failure)
    else:
        robot.real_arm.set_state.return_value = stop_failure
        expected_message = f"stop controller failed .*SDK code {stop_failure}"
    camera = Mock(is_connected=True)
    robot.cameras = {"front": camera}
    monkeypatch.setattr(robot, "is_alive", lambda: True)
    monkeypatch.setattr(robot, "join", Mock())
    with pytest.raises(OSError, match=expected_message):
        robot.disconnect()
    assert robot.report_stop_event.is_set()
    assert not robot.is_connected
    robot.join.assert_called_once()
    robot.real_arm.disconnect.assert_called_once()
    camera.disconnect.assert_called_once()


def test_terminal_interrupt_does_not_interrupt_cleanup_twice(monkeypatch):
    def command():
        try:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        except KeyboardInterrupt:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return 130
        pytest.fail("Recording ignored the first interrupt")

    monkeypatch.setattr(uf_lerobot_record, "_run_record_command", command)
    original = signal.getsignal(signal.SIGINT)
    assert uf_lerobot_record.main() == 130
    assert signal.getsignal(signal.SIGINT) == original


def test_validator_rejects_missing_control_source_despite_valid_actions(hardware):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    del metadata["signals"]["annotation/arm/control_source"]
    meta_path.write_text(json.dumps(metadata))
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        del trajectory["annotation/arm/control_source"]
    with pytest.raises(ValueError, match="arm control source"):
        validate_episode(folder)


def test_failed_connect_uses_full_cleanup_even_after_stop_rpc_error(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="joint", robot_dof=7, gripper_type=0))
    arm = Mock(connected=True, axis=7)
    arm.set_state.side_effect = OSError("stop RPC failed")
    robot.configure = Mock(side_effect=ValueError("setup failed"))
    robot_module = importlib.import_module("lerobot_robot_ufactory.robots.uf_robot.uf_robot")
    monkeypatch.setattr(robot_module, "XArmAPI", lambda _: arm)
    with pytest.raises(ValueError, match="setup failed"):
        robot.connect()
    arm.disconnect.assert_called_once()
    assert robot.report_stop_event.is_set()
    assert not robot.is_connected


@pytest.mark.parametrize("operation", ["motion_enable", "set_gripper_enable", "set_gripper_speed"])
def test_episode_connection_rejects_controller_setup_failure(monkeypatch, operation):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="joint", robot_dof=7, gripper_type=1))
    robot.capture_episode_signals = True
    arm = Mock(connected=True, axis=7, get_err_warn_code=Mock(return_value=(0, [0, 0])))
    getattr(arm, operation).return_value = APIState.MODE_IS_NOT_CORRECT
    robot_module = importlib.import_module("lerobot_robot_ufactory.robots.uf_robot.uf_robot")
    monkeypatch.setattr(robot_module, "XArmAPI", lambda _: arm)
    monkeypatch.setattr(robot_module, "time", SimpleNamespace(sleep=lambda _: None))
    with pytest.raises(ConnectionError, match="SDK code 51"):
        robot.connect()
    arm.disconnect.assert_called_once()
    assert not robot.is_connected
    arm.set_gripper_position.assert_not_called()


@pytest.mark.parametrize("method", ["set_mode", "set_state"])
def test_rejected_control_transition_blocks_joint_and_gripper_commands(hardware, method):
    record, arm, root = hardware("gello")
    getattr(arm, method).return_value = APIState.MODE_IS_NOT_CORRECT
    with pytest.raises(ConnectionError, match="SDK code 51"):
        record(["n", "Collector", "n", "Task", "Instructions"])
    arm.set_servo_angle.assert_not_called()
    arm.getset_tgpio_modbus_data.assert_not_called()
    assert not list(root.glob("*/episodes/*"))


@pytest.mark.parametrize("reply", [[8, 0x90, 2], [], [8, 0x10, 0x07, 1, 0, 2]])
def test_unconfirmed_gripper_write_is_invalid_despite_sdk_success(hardware, reply):
    record, arm, root = hardware("gello")
    arm.mode = 0
    arm.getset_tgpio_modbus_data.side_effect = None
    arm.getset_tgpio_modbus_data.return_value = (0, reply)
    record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    folder, = root.glob("*/episodes/*")
    with h5py.File(folder / "trajectory.h5") as trajectory:
        assert trajectory["action/arm/joint_position/valid"][:].tolist() == [True]
        assert trajectory["action/gripper/gripper_position/valid"][:].tolist() == [False]
        assert trajectory["annotation/gripper/control_source/valid"][:].tolist() == [False]
    arm.getset_tgpio_modbus_data.assert_called_once()


def test_escape_stops_first_gello_move_while_controller_is_moving(hardware, monkeypatch):
    record, arm, root = hardware("gello")
    arm.mode = 0
    start = uf_lerobot_record.register_keyboard_controls

    def start_with_escape(kb_state, **kwargs):
        def state():
            assert arm.set_servo_angle.call_args.kwargs["wait"] is False
            kb_state.set_event("exit")
            return APIState.NORMAL, 1

        arm.get_state.side_effect = state
        return start(kb_state, **kwargs)

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start_with_escape)
    record(["n", "Collector", "n", "Task", "Instructions", "fail", "no"])  # Discard the stopped trial.
    arm.get_state.assert_called_once()
    arm.set_servo_angle.assert_called_once()
    arm.set_state.assert_any_call(4)
    arm.getset_tgpio_modbus_data.assert_not_called()
    assert not list(root.glob("*/episodes/*"))


def test_first_gello_move_waits_for_motion_that_starts_after_submission(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="joint", robot_dof=7, gripper_type=0))
    robot.capture_episode_signals = robot._is_connected = True
    arm = Mock(connected=True, error_code=0, mode=0)
    robot.real_arm = arm
    arm.set_servo_angle.return_value = APIState.NORMAL
    arm.get_state.side_effect = [(0, 2), (0, 2), (0, 1), (0, 2), (0, 2)]
    arm.get_cmdnum.return_value = (0, 0)
    robot_module = importlib.import_module("lerobot_robot_ufactory.robots.uf_robot.uf_robot")
    monkeypatch.setattr(robot_module, "time", SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 0.0,
                                                             monotonic_ns=lambda: 0, perf_counter=lambda: 0.0))
    robot.send_action({f"J{i}.pos": 0.0 for i in range(1, 8)}, stop_requested=lambda: False)
    assert arm.get_state.call_count == 5
    assert arm.set_servo_angle.call_args.kwargs["wait"] is False
    arm.set_state.assert_not_called()


def test_escape_cancels_configured_homing_before_enabling_tracking(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    robot = UFRobot(UFRobotConfig(control_space="joint", robot_dof=7, gripper_type=0, start_joints=(0,) * 7))
    arm = Mock(connected=True, error_code=0)
    robot.real_arm = arm
    arm.get_err_warn_code.return_value = (0, [0, 0])
    arm.set_servo_angle.return_value = APIState.NORMAL
    arm.get_state.return_value = (0, 1)
    robot_module = importlib.import_module("lerobot_robot_ufactory.robots.uf_robot.uf_robot")
    monkeypatch.setattr(robot_module, "time", SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 0.0))
    robot.configure(stop_requested=lambda: arm.get_state.called)
    assert arm.set_servo_angle.call_args.kwargs["wait"] is False
    assert [call.args for call in arm.set_state.call_args_list] == [(0,), (4,)]
    arm.set_mode.assert_called_once_with(0)


def test_failed_controller_stop_fails_recording_but_keeps_finalized_episode(hardware):
    record, arm, root = hardware("gello")
    arm.set_state.side_effect = lambda state: APIState.RES_TIMEOUT if state == 4 else APIState.NORMAL
    with pytest.raises(ConnectionError, match="stop controller"):
        record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    arm.disconnect.assert_called_once()
    folder, = root.glob("*/episodes/*")
    validate_episode(folder)


@pytest.mark.parametrize("key", ["J1.pos", "gripper.pos"])
def test_nonfinite_target_blocks_arm_and_gripper_and_keeps_valid_prefix(hardware, monkeypatch, key):
    record, arm, root = hardware("gello")
    teleop = uf_lerobot_record.make_teleoperator_from_config(None)
    get_action = teleop.get_action

    def action_after_first_step():
        action = get_action()
        if arm.set_servo_angle.call_count:
            action[key] = float("nan")
        return action

    monkeypatch.setattr(teleop, "get_action", action_after_first_step)
    with pytest.raises(OSError, match="finite scalars"):
        record(["n", "Collector", "n", "Task", "Instructions", "fail", "yes"])
    arm.set_servo_angle.assert_called_once()
    arm.getset_tgpio_modbus_data.assert_called_once()
    folder, = root.glob("*/episodes/*")
    assert json.loads((folder / "metadata.json").read_text())["num_timesteps"] == 1
    validate_episode(folder)


@pytest.mark.parametrize("phase", ["capture", "flush"])
def test_encoder_failure_keeps_robot_data_and_healthy_view(hardware, monkeypatch, phase):
    record, arm, root = hardware("gello")
    failed_camera = "external_1"
    failure = RuntimeError("synthetic encoder error")
    if phase == "capture":
        select = episode_rgb.CameraRig.select

        def select_with_encoder_error(rig, videos, **kwargs):
            if arm.set_servo_angle.call_count >= 2:
                videos[failed_camera].error = failure
            return select(rig, videos, **kwargs)

        monkeypatch.setattr(episode_rgb.CameraRig, "select", select_with_encoder_error)
    else:
        close = episode_rgb.RGBVideo.__exit__

        def fail_after_flush(writer, *exc):
            close(writer, *exc)
            if writer.spec["id"] == failed_camera:
                writer.error = failure

        monkeypatch.setattr(episode_rgb.RGBVideo, "__exit__", fail_after_flush)

    review = uf_lerobot_record.review_episode

    def review_after_stop(**kwargs):
        assert kwargs["only_fail"] is True
        arm.set_state.assert_any_call(4)
        return review(**kwargs)

    monkeypatch.setattr(uf_lerobot_record, "review_episode", review_after_stop)
    with pytest.raises(OSError, match="synthetic encoder error"):
        record(["n", "Collector", "n", "Task", "Instructions", "fail", "yes"])
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["outcome"] == "fail"
    assert metadata["num_timesteps"] >= 2
    assert metadata["missing_rgb"][failed_camera]["reason"] == "encoding_failed"
    assert {file.name for file in (folder / "videos").iterdir()} == {"external_2.mp4"}
    validate_episode(folder)


@pytest.mark.parametrize("field, value", [("fps", float("inf")), ("episode_time_s", float("nan")), ("num_episodes", 1.5)])
def test_profile_rejects_invalid_recording_limits(field, value):
    path = Path(__file__).parents[1] / "config/liralab/xarm7_216_gello.yaml"
    profile = yaml.safe_load(path.read_text())
    profile["dataset"][field] = value
    with pytest.raises(ValueError, match="finite and positive"):
        validate_profile(profile, RIGHT)


@pytest.mark.parametrize("missing", ["session_id", "setup_id", "user_id", "task"])
def test_detached_episode_requires_identity_snapshot(hardware, tmp_path, missing):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    original, = root.glob("*/episodes/*")
    detached = tmp_path / original.name
    shutil.copytree(original, detached)
    meta_path = detached / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    del metadata[missing]
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=missing):
        validate_episode(detached)


def test_validator_requires_both_xarm_controls(hardware):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    control = metadata["control"].pop()
    assert control["component_id"] == "gripper"
    paths = (control["action_stream"], "annotation/gripper/control_source")
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        for path in paths:
            del metadata["signals"][path]
            del trajectory[path]
    meta_path.write_text(json.dumps(metadata))
    # The shared validator accepts any consistent set of controls; this collector requires both.
    validate_episode(folder)
    with pytest.raises(ValueError, match="xArm controlled components"):
        xarm_requirements([SimpleNamespace(robot_id="robot_0", arm="arm", gripper="gripper")])(metadata)


@pytest.mark.parametrize("field", ["episode_id", "session_id", "started_at_utc", "camera transform", "control step timing"])
def test_validator_rejects_invalid_episode_format(hardware, field):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    if field == "control step timing":
        with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
            path = "steps/timestamp_ns"
            times = trajectory[path][:].astype(np.float64)
            del trajectory[path]
            trajectory[path] = times
    elif field == "camera transform":
        metadata["transforms"] = [transform for transform in metadata["transforms"]
                                  if transform["child_frame"] != "external_1_rgb_optical"]
    elif field == "session_id":
        metadata[field] = metadata["setup_id"] + "__invalid-session"
    elif field == "started_at_utc":
        metadata[field] = "2026-11-30T10:00:00-08:00"
    else:
        metadata[field] = "invalid-uuid"
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=field):
        validate_episode(folder)


@pytest.mark.parametrize("defect", ["missing_measured_joints", "wrong_action_representation"])
def test_validator_enforces_required_xarm_signal_semantics(hardware, defect):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    if defect == "missing_measured_joints":
        name = "observation/arm/joint_position"
        del metadata["signals"][name]
        with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
            del trajectory[name]
        reason = "measured joint position"
    else:
        next(control for control in metadata["control"] if control["component_id"] == "arm")["representation"] = "ee_pose"
        reason = "action description"
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=reason):
        validate_episode(folder)


@pytest.mark.parametrize("defect, reason", [
    ("matrix_timestamps", "frame timing"),
    ("host_only_capture_time", "clock source|timestamp source"),
    ("different_reference_path", "frame paths|declared streams"),
])
def test_validator_rejects_inconsistent_rgb_timing_arrays(hardware, defect, reason):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    rgb = metadata["cameras"]["external_1"]["modalities"]["rgb"]
    step_path = rgb["step_frame_index_path"]
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        if defect == "matrix_timestamps":
            paths = (rgb["hdf5_group"] + "/timestamp_ns", rgb["timestamp_source_path"])
            for path in paths:
                column = trajectory[path][:].reshape(-1, 1)
                del trajectory[path]
                trajectory[path] = column
            trajectory[step_path][:] = -1
        elif defect == "host_only_capture_time":
            assert rgb["clock_source_id"] == "host"
            trajectory[rgb["timestamp_source_path"]][0] = 1
        else:
            rgb["step_frame_index_path"] = "/steps/alternate_reference"
            trajectory[rgb["step_frame_index_path"]] = trajectory[step_path][:]
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=reason):
        validate_episode(folder)


@pytest.mark.parametrize("defect, reason", [
    ("joint_action_in_degrees", "action/arm/joint_position units"),
    ("pose_stream_points_at_gripper", "dynamic transform pose stream"),
    ("gripper_open_value_flipped", "closedness convention"),
    ("label_count_mismatch", "labels"),
])
def test_validator_rejects_wrong_physical_meaning(hardware, defect, reason):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    signals = metadata["signals"]
    if defect == "joint_action_in_degrees":
        # Consistent between control and signal, but the stored values are radians.
        signals["action/arm/joint_position"]["units"] = "deg"
        next(c for c in metadata["control"] if c["component_id"] == "arm")["units"] = "deg"
    elif defect == "pose_stream_points_at_gripper":
        dynamic = next(t for t in metadata["transforms"] if t["type"] == "dynamic")
        dynamic["pose_stream"] = "observation/gripper/gripper_position"
    elif defect == "gripper_open_value_flipped":
        signals["observation/gripper/gripper_position"]["open_value"] = 1.0
    else:
        signals["observation/arm/joint_velocity"]["labels"] = ["joint1"]
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=reason):
        validate_episode(folder)


def test_ctrl_c_while_closing_video_waits_for_encoder(tmp_path):
    spec = {"id": "external_1", "fps": 30, "intrinsics": {"image_size": [64, 48]}}
    video = episode_rgb.RGBVideo(tmp_path / "external_1.mp4", spec)
    video.thread = Mock(is_alive=Mock(side_effect=[True, True, False]),
                        join=Mock(side_effect=[KeyboardInterrupt, None]))
    with pytest.raises(KeyboardInterrupt):
        video.__exit__(None, None, None)
    # The interrupted join is retried before the folder can be cleaned up.
    assert video.thread.join.call_count == 2
    assert video.stop.is_set()


def test_camera_failure_during_first_gello_move_stops_arm_before_gripper(hardware, monkeypatch):
    record, arm, root = hardware("gello")
    arm.mode = 0
    rigs = []
    rig_class = episode_rgb.CameraRig
    original_enter = rig_class.__enter__

    def enter(rig):
        rigs.append(rig)
        return original_enter(rig)

    def state():
        # The camera drops out while the controller is still moving to the leader pose.
        with rigs[0].lock:
            rigs[0].errors["external_1"] = OSError("camera unplugged")
        return APIState.NORMAL, 1

    monkeypatch.setattr(rig_class, "__enter__", enter)
    arm.get_state.side_effect = state
    with pytest.raises(ConnectionError, match="camera unplugged"):
        record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    arm.get_state.assert_called_once()
    arm.set_state.assert_any_call(4)
    arm.getset_tgpio_modbus_data.assert_not_called()
    folder, = root.glob("*/episodes/*")
    assert json.loads((folder / "metadata.json").read_text())["outcome"] == "fail"


@contextmanager
def held_by_another_program(name):
    """Hold a system lock through a separate open file, as another process would."""
    import fcntl

    from lerobot_robot_ufactory.utils import system_lock

    with open(system_lock.lock_path(name), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def test_one_arm_cannot_be_opened_by_two_programs(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot import uf_robot
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    sdk = Mock()
    monkeypatch.setattr(uf_robot, "XArmAPI", sdk)
    robot = UFRobot(UFRobotConfig(robot_ip="192.168.1.216", robot_dof=7))
    with held_by_another_program("xarm-192.168.1.216"):
        with pytest.raises(ConnectionError, match="already in use"):
            robot.connect()
    sdk.assert_not_called()  # Refused before any controller connection was made.


def test_disconnect_releases_the_arm_lock(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot import uf_robot
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig
    from lerobot_robot_ufactory.utils import system_lock

    monkeypatch.setattr(uf_robot, "XArmAPI", Mock(return_value=Mock(connected=False)))
    robot = UFRobot(UFRobotConfig(robot_ip="192.168.1.216", robot_dof=7))
    with pytest.raises(ConnectionError):
        robot.connect()  # The controller is unreachable; cleanup must free the lock.
    assert system_lock._held == {}
    with held_by_another_program("xarm-192.168.1.216"):
        pass


def test_gripper_fault_mid_episode_is_kept_as_failed_trial(hardware):
    record, arm, root = hardware("gello")
    # SDK 1.18.4 returns a bare error code (not a pair) when the gripper reports a fault.
    arm.get_gripper_position.side_effect = chain(repeat((0, 600), 4), repeat(APIState.END_EFFECTOR_HAS_FAULT))
    with pytest.raises(ConnectionError, match="gripper feedback unavailable"):
        record(["n", "Collector", "n", "Task", "Instructions", "", "yes"])
    folder, = root.glob("*/episodes/*")
    assert json.loads((folder / "metadata.json").read_text())["outcome"] == "fail"
    arm.set_state.assert_any_call(4)


def test_failed_first_gripper_read_does_not_close_the_gripper(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot import uf_robot
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig
    from lerobot_robot_ufactory.teleoperators.space_mouse.space_mouse_config import SpaceMouseTeleopConfig

    monkeypatch.setattr(uf_robot.time, "sleep", lambda s: None)
    robot = UFRobot(UFRobotConfig(robot_dof=7, control_space="cartesian", gripper_type=1,
                                  start_joints=None, max_linear_velocity=50))
    arm = Mock(error_code=0, mode=7, connected=True)
    arm.get_err_warn_code.return_value = (0, [0, 0])
    arm.get_gripper_position.return_value = (3, None)  # Transient read failure.
    arm.getset_tgpio_modbus_data.return_value = (0, [])
    robot.real_arm, robot._is_connected = arm, True
    monkeypatch.setattr(robot, "start", lambda: None)
    robot.configure()
    robot._rt_report_normal = True
    robot.rt_receive_ns = time.monotonic_ns()
    robot.rt_actual_tcp_pose = [300.0, 0.0, 400.0, 0.0, 0.0, 1.0]
    robot.rt_actual_tcp_speed = [0.0] * 6
    observation = robot.get_observation()
    assert observation["gripper.pos"] == 0.0  # Just opened by configure().
    teleop = SpaceMouseTeleop(SpaceMouseTeleopConfig(use_gripper=True))
    teleop._is_connected = True
    teleop.set_teleop_enabled(True, observation)
    robot.send_action(teleop.get_action())
    packet = arm.getset_tgpio_modbus_data.call_args.args[0]
    assert struct.unpack(">i", bytes(packet[7:11]))[0] == 800  # Stays open (800 = open, 0 = closed).



class _PreemptedAfterEmpty(Queue):
    """Lets other threads run right after get() decides the queue is empty."""

    hook = None

    def get(self, block=True, timeout=None):
        try:
            return super().get(block, timeout)
        except Empty:
            hook, self.hook = self.hook, None
            if hook is not None:
                hook()
            raise


def test_encoder_writes_a_frame_queued_just_before_stop(tmp_path):
    spec = {"id": "external_1", "fps": 15, "intrinsics": {"image_size": [64, 48]}}
    video = episode_rgb.RGBVideo(tmp_path / "external_1.mp4", spec)
    video.pending = _PreemptedAfterEmpty(maxsize=video.pending.maxsize)
    image = np.full((48, 64, 3), 128, np.uint8)
    with video:
        for number in range(3):
            video.add(image, number * 66_000_000, number, False)
        while not video.pending.empty():
            time.sleep(0.01)

        def final_frame_then_episode_end():
            video.add(image, 3 * 66_000_000, 3, False)
            video.stop.set()

        video.pending.hook = final_frame_then_episode_end
    with av.open(str(tmp_path / "external_1.mp4")) as container:
        decoded = sum(1 for _ in container.decode(video=0))
    assert video.error is None
    assert len(video.timestamps) == decoded == 4


def test_fresh_feedback_received_just_before_start_is_kept_at_step_0(hardware, monkeypatch):
    run, _, root = hardware("spacemouse")
    robot = uf_lerobot_record.make_robot_from_config(None)
    read = UFRobot.get_observation.__get__(robot)

    def observation_from_periodic_report():
        robot.rt_receive_ns = time.monotonic_ns() - 4_000_000  # The latest packet is 4 ms old.
        return read()

    monkeypatch.setattr(robot, "get_observation", observation_from_periodic_report)
    run(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    with h5py.File(folder / "trajectory.h5") as h5:
        assert h5["observation/arm/joint_position/valid"][:].all()
        assert h5["observation/arm/ee_pose/valid"][:].all()
    validate_episode(folder)


def test_slow_start_metadata_never_exceeds_the_profile_speed(hardware):
    run, arm, root = hardware("gello")
    run(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    arm_control = next(c for c in json.loads((folder / "metadata.json").read_text())["control"]
                       if c["component_id"] == "arm")
    sent = {c.kwargs["speed"] for c in arm.set_servo_angle.call_args_list}
    assert arm_control["initial_speed_limit_rad_s"] == arm_control["max_speed_rad_s"] == pytest.approx(np.radians(10))
    assert np.allclose(sorted(sent), [np.radians(10)])


def test_each_configure_restarts_the_slow_leader_sync(monkeypatch):
    from lerobot_robot_ufactory.robots.uf_robot import uf_robot
    from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig

    monkeypatch.setattr(uf_robot.time, "sleep", lambda s: None)
    robot = UFRobot(UFRobotConfig(robot_dof=7, control_space="joint", gripper_type=0, start_joints=None))
    robot.real_arm = Mock(error_code=0, get_err_warn_code=Mock(return_value=(0, [0, 0])))
    robot._cmd_cnt = 50  # Commands from a previous trial.
    robot.configure()
    assert robot._cmd_cnt == 0



def test_missing_collection_folder_is_not_created(monkeypatch, tmp_path):
    root = tmp_path / "shared" / "xarm-collection"
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked before checking the folder"))
    with pytest.raises(ValueError, match="does not exist"):
        create_session(root, "liralab_xarm7_right")
    assert not root.exists()


def test_shared_files_take_the_collection_folder_group(monkeypatch, tmp_path):
    root = tmp_path / "collection"
    root.mkdir()
    answers = iter(["n", "Collector", "n", "Task", "Instructions"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    chowned = []
    monkeypatch.setattr(os, "chown", lambda path, uid, gid: chowned.append((Path(path).name, gid)))
    folder, _ = create_session(root, "liralab_xarm7_right")
    group = root.stat().st_gid
    assert {name for name, gid in chowned if gid == group} >= {".registry.lock", folder.name}
    for name in ("users.json", "tasks.json", ".registry.lock"):
        assert (root / name).stat().st_mode & 0o777 == 0o664  # Readable by every lab account.
    assert folder.stat().st_mode & 0o2775 == 0o2775



def test_success_is_not_offered_when_a_camera_recorded_no_frames(hardware):
    run, _, root = hardware("spacemouse", empty_cameras=("external_1",))
    # "success" is refused, Enter takes the default (fail), and the trial is kept.
    run(["n", "Collector", "n", "Task", "Instructions", "success", "", "yes"])
    folder, = root.glob("*/episodes/*")
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["outcome"] == "fail" and "external_1" in metadata["missing_rgb"]
    validate_episode(folder)


def test_escape_asks_about_the_current_trial_and_can_keep_it(hardware, monkeypatch):
    run, arm, root = hardware("gello")
    start = uf_lerobot_record.register_keyboard_controls

    def start_with_escape(kb_state, **kwargs):
        def servo(**_kwargs):
            if arm.set_servo_angle.call_count == 3:
                kb_state.set_event("exit")
            return APIState.NORMAL

        arm.set_servo_angle.side_effect = servo
        return start(kb_state, **kwargs)

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start_with_escape)
    run(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    assert json.loads((folder / "metadata.json").read_text())["num_timesteps"] == 3
    arm.disconnect.assert_called_once()  # The arm was stopped before the question.


def test_a_kept_trial_that_fails_to_save_is_moved_aside_not_deleted(hardware, monkeypatch):
    from lerobot_robot_ufactory.episode_format import validate as episode_module

    run, _, root = hardware("gello")

    def broken_validation(folder, session=None):
        raise ValueError("Episode validation failed: simulated")

    monkeypatch.setattr(episode_module, "validate_episode", broken_validation)
    with pytest.raises(ValueError, match="simulated"):
        run(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    assert not list(root.glob("*/episodes/*"))
    kept, = root.glob("*/failed_saves/episode_000000-*")
    assert (kept / "trajectory.h5").is_file() and (kept / "metadata.json").is_file()



@pytest.mark.parametrize("defect, reason", [
    ("rgb_pixels_in_hdf5", "declared streams"),
    ("unregistered_video", "video files"),
    ("action_after_next_step", "submission timing"),
    ("shuffled_velocity_labels", "joint order"),
    ("missing_field", "missing or malformed|declared streams"),
])
def test_validator_rejects_data_the_spec_forbids(hardware, defect, reason):
    record, _, root = hardware("gello")
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    folder, = root.glob("*/episodes/*")
    meta_path = folder / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        if defect == "rgb_pixels_in_hdf5":
            trajectory["cameras/external_1/rgb/pixels"] = np.zeros((2, 48, 64, 3), np.uint8)
        elif defect == "action_after_next_step":
            times = trajectory["action/arm/joint_position/timestamp_ns"]
            steps = trajectory["steps/timestamp_ns"][:]
            times[0] = steps[1] + 1  # Still increasing, but submitted during the next step.
            trajectory["annotation/arm/control_source/timestamp_ns"][0] = steps[1] + 1
    if defect == "unregistered_video":
        shutil.copy(folder / "videos/external_1.mp4", folder / "videos/wrist.mp4")
    elif defect == "shuffled_velocity_labels":
        metadata["signals"]["observation/arm/joint_velocity"]["labels"].reverse()
    elif defect == "missing_field":
        del metadata["cameras"]["external_1"]["modalities"]["rgb"]["timestamp_source_path"]
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=reason):
        validate_episode(folder)


def test_keys_pressed_during_the_trial_are_dropped_before_the_review(monkeypatch):
    import termios

    flushed = []
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(termios, "tcflush", lambda stream, queue: flushed.append(queue))
    answers = iter(["s", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert uf_lerobot_record.review_episode(default_discard=False, command_failed=False,
                                            only_fail=False) == ("success", True)
    assert flushed == [termios.TCIFLUSH]



def test_teleop_refuses_a_busy_arm_before_opening_the_gello(monkeypatch):
    from lerobot_robot_ufactory.scripts import uf_robot_teleop
    from test_liralab_gello import config

    cfg = config(monkeypatch, "xarm7_216_gello.yaml", uf_robot_teleop)
    opened = []
    teleop = Mock(connect=lambda: opened.append("GELLO port opened"))
    monkeypatch.setattr(uf_robot_teleop, "make_teleoperator_from_config", lambda c: teleop)
    monkeypatch.setattr(uf_robot_teleop, "make_robot_from_config", lambda c: Mock())
    with held_by_another_program("xarm-192.168.1.216"):
        with pytest.raises(ConnectionError, match="already in use"):
            uf_robot_teleop.teleop_loop(cfg)
    assert opened == []


def test_recording_refuses_a_busy_gello_before_creating_a_session(hardware):
    run, _, root = hardware("gello")
    from lerobot_robot_ufactory.utils.gello_setup import lock_devices  # noqa: F401  (same lock names)

    port = Path("/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT8ISRWA-if00-port0").resolve()
    with held_by_another_program(f"gello-{port}"):
        with pytest.raises(ConnectionError, match="GELLO .* already in use"):
            run(["n", "Collector", "n", "Task", "Instructions"])
    assert not list(root.glob("liralab_xarm7_right__*"))  # No empty session folder was left behind.


def test_a_kept_trial_stays_on_disk_when_it_cannot_be_moved_aside(hardware, monkeypatch):
    from lerobot_robot_ufactory.episode_format import validate as episode_module

    run, _, root = hardware("gello")

    def disk_full(folder, session=None):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(episode_module, "validate_episode", disk_full)
    real_mkdir = Path.mkdir

    def mkdir(path, *args, **kwargs):
        if path.name == "failed_saves":
            raise OSError(28, "No space left on device")
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    with pytest.raises(OSError, match="No space"):
        run(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    left, = root.glob("*/episodes/episode_000000.tmp")
    assert (left / "trajectory.h5").is_file()
