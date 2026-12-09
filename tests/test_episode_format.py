"""The setup-independent format: frame graph, collection modes, depth, two-arm naming and the inspector."""

import json
import shutil
from unittest.mock import Mock

import h5py
import numpy as np
import pytest

from lerobot_robot_ufactory.episode_format.validate import validate_episode
from lerobot_robot_ufactory.robots.uf_robot.multiple_uf_robot import MultipleUFRobot
from lerobot_robot_ufactory.scripts import uf_episode_inspect, uf_lerobot_record
from lerobot_robot_ufactory.scripts._uf_lerobot import episode_rgb
from lerobot_robot_ufactory.scripts._uf_lerobot.setup_config import load_setup, load_setups
from lerobot_robot_ufactory.teleoperators.gello_teleop.multiple_gello_teleop import MultipleGelloTeleop

from test_liralab_gello import config
from test_robot_episode import (  # noqa: F401  (hardware is a fixture)
    SETUPS, SimulatedCameras, collection, hardware, lab_setup, simulated_arm, simulated_gello,
)

ANSWERS = ["n", "Collector", "n", "Task", "Instructions", "success", "yes"]
BASE_FROM_RIG = [[0, 0, -1, 1.2], [-1, 0, 0, 0.1], [0, 1, 0, 0.6], [0, 0, 0, 1.0]]


def recorded(hardware, **options):
    run, arm, root = hardware("gello", **options)
    run(ANSWERS)
    folder, = root.glob("*/episodes/episode_*")
    return folder, root


def edit(folder, change):
    path = folder / "metadata.json"
    metadata = json.loads(path.read_text())
    change(metadata)
    path.write_text(json.dumps(metadata))


def measured_link(world_offset):
    return {"robot_0": {"status": "available", "calibration": {
        "calibration_id": "arm216-robot-camera-test", "T_robot_base_from_camera_reference": BASE_FROM_RIG,
        "controller_world_offset": {"source": "xarm_sdk_controller_report", **world_offset},
        "residuals": {"reprojection": {"rms_px": 0.8}},
    }}}


def test_unmeasured_robot_camera_link_is_declared_and_reported(hardware, capsys):
    folder, root = recorded(hardware)
    metadata = json.loads((folder / "metadata.json").read_text())
    gap, = metadata["unresolved_transforms"]
    assert (gap["parent_frame"], gap["child_frame"]) == ("robot_base", "camera_rig_reference")
    assert "not measured" in gap["reason"]
    assert uf_episode_inspect.main([str(root)]) == 0
    output = capsys.readouterr().out
    assert "OK      episode_000000: success" in output
    assert "no calibrated transform from robot_base to camera_rig_reference" in output
    # Leaving the link out instead of declaring it breaks the frame graph.
    edit(folder, lambda m: m.pop("unresolved_transforms"))
    with pytest.raises(ValueError, match="frame graph"):
        validate_episode(folder)


def test_measured_link_is_stored_as_a_static_transform(hardware):
    # The simulated controller reports this world offset (see simulated_arm).
    folder, _ = recorded(hardware, robot_camera=measured_link(
        {"translation_m": [-0.01, 0.02, 0.0], "rotation_rpy_rad": [0.0, 0.0, -np.pi / 2]}))
    metadata = json.loads((folder / "metadata.json").read_text())
    link, = [t for t in metadata["transforms"] if t["child_frame"] == "camera_rig_reference"]
    assert link["parent_frame"] == "robot_base" and link["type"] == "static"
    assert link["T_parent_child"] == BASE_FROM_RIG and link["calibration_id"] == "arm216-robot-camera-test"
    assert "unresolved_transforms" not in metadata
    # The simulated cameras skip a frame on purpose; nothing else is reported.
    assert all("dropped or rejected frames" in warning for warning in validate_episode(folder))


def test_link_is_withheld_when_the_controller_world_offset_changed(hardware):
    folder, _ = recorded(hardware, robot_camera=measured_link(
        {"translation_m": [0.0, 0.0, 0.0], "rotation_rpy_rad": [0.0, 0.0, 0.0]}))
    metadata = json.loads((folder / "metadata.json").read_text())
    assert not [t for t in metadata["transforms"] if t["child_frame"] == "camera_rig_reference"]
    gap, = metadata["unresolved_transforms"]
    assert "world offset" in gap["reason"]


def test_control_source_must_agree_with_the_collection_mode(hardware):
    folder, _ = recorded(hardware)
    edit(folder, lambda m: m.update(collection_mode="policy"))
    with pytest.raises(ValueError, match="collection_mode policy"):
        validate_episode(folder)
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        for component in ("arm", "gripper"):
            trajectory[f"annotation/{component}/control_source/value"][:] = 0
    validate_episode(folder)
    edit(folder, lambda m: m.update(collection_mode="interactive"))
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        trajectory["annotation/arm/control_source/value"][0] = 1  # A human took over the arm for one step.
    validate_episode(folder)
    edit(folder, lambda m: m.update(collection_mode="autonomous"))
    with pytest.raises(ValueError, match="collection_mode"):
        validate_episode(folder)


@pytest.mark.parametrize("compression", ["gzip", None])
def test_depth_needs_lossless_compression_and_a_description(hardware, compression):
    folder, _ = recorded(hardware)
    with h5py.File(folder / "trajectory.h5", "r+") as trajectory:
        times = trajectory["cameras/external_2/rgb/timestamp_ns"][:]
        steps = trajectory["steps/cameras/external_2/rgb/frame_index"][:]
        depth = np.full((len(times), 48, 64), 1200, np.uint16)
        trajectory.create_dataset("cameras/external_2/depth/value", data=depth, compression=compression)
        trajectory["cameras/external_2/depth/timestamp_ns"] = times
        trajectory["cameras/external_2/depth/valid"] = np.ones(len(times), np.bool_)
        trajectory["steps/cameras/external_2/depth/frame_index"] = steps

    def add_depth(metadata):
        rgb = metadata["cameras"]["external_2"]["modalities"]["rgb"]
        metadata["cameras"]["external_2"]["modalities"]["depth"] = {
            "hdf5_group": "/cameras/external_2/depth",
            "step_frame_index_path": "/steps/cameras/external_2/depth/frame_index",
            "width": 64, "height": 48, "depth_scale_m_per_unit": 0.001, "invalid_value": 0,
            "valid_range_m": [0.2, 4.0], "depth_type": "optical_axis_depth", "registered_to_rgb": True,
            "clock_source_id": rgb["clock_source_id"], "timestamp_semantics": rgb["timestamp_semantics"],
            "frame_selection": "latest_available", "max_age_ns": rgb["max_age_ns"],
            "optical_frame": rgb["optical_frame"], "intrinsics": rgb["intrinsics"],
        }

    edit(folder, add_depth)
    if compression:
        validate_episode(folder)
    else:
        with pytest.raises(ValueError, match="lossless"):
            validate_episode(folder)


def test_two_arm_recording_names_components_per_side(monkeypatch, tmp_path):
    cfg = config(monkeypatch, "dual_xarm7_gello.yaml", uf_lerobot_record)
    cfg.dataset.fps, cfg.dataset.episode_time_s, cfg.dataset.num_episodes = 15, .45, 1
    cfg.display_data = False
    root = tmp_path / "collection"
    root.mkdir()
    setup = lab_setup(("arm216", "192.168.1.216"), ("arm239", "192.168.1.239"))
    robot = MultipleUFRobot(uf_lerobot_record.without_cameras(cfg.robot))
    arms = {key: simulated_arm(monkeypatch, child) for key, child in robot.robots.items()}
    monkeypatch.setattr(robot, "configure", Mock())
    teleop = MultipleGelloTeleop(cfg.teleop)
    for child in teleop.teleops.values():
        simulated_gello(monkeypatch, child)
    monkeypatch.setattr(teleop, "connect", lambda: None)
    monkeypatch.setattr(teleop, "disconnect", lambda: None)
    monkeypatch.setattr(teleop, "get_action", lambda: {
        f"{key}.{name}": value for key, child in teleop.teleops.items() for name, value in child.get_action().items()})
    monkeypatch.setattr(uf_lerobot_record, "make_robot_from_config", lambda c: robot)
    monkeypatch.setattr(uf_lerobot_record, "make_teleoperator_from_config", lambda c: teleop)
    monkeypatch.setattr(episode_rgb, "CameraRig", SimulatedCameras)

    def start(kb_state, **kwargs):
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", start)
    answers = iter(ANSWERS)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    uf_lerobot_record.record(cfg, collection=collection(root, setup=setup))

    folder, = root.glob("liralab_dual_xarm7__*/episodes/episode_000000")
    assert validate_episode(folder)  # Warnings: neither robot-camera link is measured yet.
    metadata = json.loads((folder / "metadata.json").read_text())
    assert {c["component_id"] for c in metadata["control"]} == {"right_arm", "right_gripper", "left_arm", "left_gripper"}
    assert metadata["robots"]["robot_0"]["base_frame"] == "right_robot_base"
    assert metadata["robots"]["robot_1"]["configuration"]["target_address"] == "192.168.1.239"
    with h5py.File(folder / "trajectory.h5") as trajectory:
        assert trajectory["action/left_arm/joint_position/value"].shape[1] == 7
        assert trajectory["observation/right_gripper/gripper_position/valid"][:].all()
    assert {gap["parent_frame"] for gap in metadata["unresolved_transforms"]} == {"right_robot_base", "left_robot_base"}
    for arm in arms.values():
        arm.set_servo_angle.assert_called()


def test_inspector_flags_invalid_episodes_and_leftovers(hardware, capsys):
    folder, root = recorded(hardware)
    copy = folder.with_name("episode_000001")
    shutil.copytree(folder, copy)  # Its metadata still says episode 0.
    (folder.parent / "episode_000002.tmp").mkdir()
    assert uf_episode_inspect.main([str(root)]) == 1
    output = capsys.readouterr().out
    assert "INVALID episode_000001: Episode validation failed: episode number" in output
    assert "episode_000002.tmp: unfinished recording" in output
    assert uf_episode_inspect.main([str(folder), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and report["components"] == ["arm", "gripper"]


def test_lab_setup_files_load_and_reject_ambiguity(tmp_path):
    setups = {setup["setup_id"]: setup for setup in load_setups(SETUPS)}
    assert set(setups) == {"liralab_xarm7_right", "liralab_xarm7_left", "liralab_dual_xarm7"}
    assert lab_setup(("arm239", "192.168.1.239"))["setup_id"] == "liralab_xarm7_left"
    text = (SETUPS / "liralab_dual_xarm7.yaml").read_text().replace("left_arm", "right_arm")
    broken = tmp_path / "liralab_dual_xarm7.yaml"
    broken.write_text(text)
    with pytest.raises(ValueError, match="component 'right_arm' is used twice"):
        load_setup(broken)
    renamed = tmp_path / "other_name.yaml"
    shutil.copy(SETUPS / "liralab_xarm7_right.yaml", renamed)
    with pytest.raises(ValueError, match="file name must be liralab_xarm7_right.yaml"):
        load_setup(renamed)
