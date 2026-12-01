"""When tracking ends (trial end, pause, Esc, failure), the arm must be stopped right away.

The arm follows streamed targets at a capped speed (10 deg/s in the lab profiles), so it lags a
fast leader. Merely stopping new targets would let it keep moving toward the last one.
"""

from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from lerobot_robot_ufactory.robots.uf_robot import UFRobot
from lerobot_robot_ufactory.scripts import uf_lerobot_record, uf_robot_teleop
from lerobot_robot_ufactory.teleoperators.gello_teleop import GelloTeleop
from test_liralab_gello import config
from test_robot_episode import hardware  # noqa: F401


@pytest.mark.parametrize("how", ["right_arrow", "time_limit"])
def test_arm_is_stopped_before_the_trial_review(hardware, monkeypatch, how):  # noqa: F811
    record, arm, _ = hardware("gello")
    teleop = uf_lerobot_record.make_teleoperator_from_config(None)
    kb = None

    def keyboard(kb_state, **kwargs):
        nonlocal kb
        kb = kb_state
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", keyboard)
    steps = count()  # The operator swings J1 far faster than the arm may follow.
    monkeypatch.setattr(teleop, "get_action", lambda: {f"J{i}.pos": 0.2 for i in range(1, 8)}
                        | {"J1.pos": 0.2 + 0.1 * next(steps), "gripper.pos": 0.0})

    def servo(**kwargs):
        if how == "right_arrow" and arm.set_servo_angle.call_count == 4:
            kb.set_event("exit_early", True)
        return 0

    arm.set_servo_angle.side_effect = servo
    stopped_at_review = []
    original_review = uf_lerobot_record.review_episode

    def review(**kwargs):
        stopped_at_review.append(call(4) in arm.set_state.call_args_list)
        return original_review(**kwargs)

    monkeypatch.setattr(uf_lerobot_record, "review_episode", review)
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes"])
    assert stopped_at_review == [True]


def test_spacemouse_reenables_the_arm_for_the_next_trial(hardware, monkeypatch):  # noqa: F811
    record, arm, root = hardware("spacemouse", num_episodes=2)
    record(["n", "Collector", "n", "Task", "Instructions", "success", "yes", "success", "yes"])
    assert len(list(root.glob("*/episodes/episode_*"))) == 2
    names = [(c[0], c.args) for c in arm.method_calls if c[0] in ("set_state", "set_mode", "set_position_aa")]
    first_stop = names.index(("set_state", (4,)))
    after_stop = names[first_stop + 1:]
    # Before the second trial streams targets, the controller is put back in mode 7 and enabled.
    first_target = next(i for i, (name, _) in enumerate(after_stop) if name == "set_position_aa")
    assert ("set_mode", (7,)) in after_stop[:first_target]
    assert ("set_state", (0,)) in after_stop[:first_target]


def test_teleop_pause_stops_the_arm_and_resume_reenables_it(monkeypatch):
    cfg = config(monkeypatch, "xarm7_216_gello.yaml", uf_robot_teleop)
    robot = UFRobot(cfg.robot)
    arm = Mock(error_code=0, mode=6, connected=True)
    arm.get_joint_states.return_value = (0, [[0.2] * 7, [0.0] * 7, [0.0] * 7])
    arm.get_gripper_position.return_value = (0, 600)
    arm.set_servo_angle.return_value = 0
    arm.set_state.return_value = arm.set_mode.return_value = 0
    arm.getset_tgpio_modbus_data.return_value = (0, [])

    def connect():
        robot.real_arm = arm
        robot._is_connected = True

    monkeypatch.setattr(robot, "connect", connect)
    teleop = GelloTeleop(cfg.teleop)
    monkeypatch.setattr(teleop, "connect", lambda: setattr(teleop, "_is_connected", True))
    monkeypatch.setattr(teleop, "disconnect", lambda: setattr(teleop, "_is_connected", False))
    monkeypatch.setattr(teleop, "get_action",
                        lambda: {f"J{i}.pos": 0.2 for i in range(1, 8)} | {"gripper.pos": 0.0})
    monkeypatch.setattr(uf_robot_teleop, "make_robot_from_config", lambda c: robot)
    monkeypatch.setattr(uf_robot_teleop, "make_teleoperator_from_config", lambda c: teleop)
    kb = {}

    def keyboard(kb_state, **kwargs):
        kb["state"] = kb_state
        return Mock(), kb_state

    monkeypatch.setattr(uf_robot_teleop, "register_keyboard_controls", keyboard)
    tick = count()
    seen = {}

    def script(_seconds):
        i = next(tick)
        keys = kb["state"].key_dict
        if i in (1, 8, 15):  # Space: start, pause, resume.
            keys["key.space"] = True
        elif i in (2, 9, 16):
            keys["key.space"] = False
        elif i == 12:
            seen["paused"] = (arm.set_state.call_args_list[-1], arm.set_servo_angle.call_count)
        elif i == 20:
            seen["resumed"] = arm.set_state.call_args_list[-1]
            keys["key.esc"] = True

    monkeypatch.setattr(uf_robot_teleop, "precise_sleep", script)
    uf_robot_teleop.teleop_loop(cfg)
    last_state_call, targets_before_pause = seen["paused"]
    assert last_state_call == call(4)
    assert seen["resumed"] == call(0)
    assert arm.set_servo_angle.call_count > targets_before_pause  # Tracking really resumed.


@pytest.mark.parametrize("trigger", ["escape", "feedback_error"])
def test_lerobot_format_stops_the_arm_before_finalizing_the_dataset(monkeypatch, tmp_path, trigger):
    cfg = config(monkeypatch, "xarm7_216_gello.yaml", uf_lerobot_record)
    cfg.display_data = False
    cfg.dataset.root = tmp_path / "ds"
    order = []
    robot = Mock(cameras={}, action_features={"J1.pos": float}, observation_features={"J1.pos": float})
    robot.name = "uf_robot"
    robot.disconnect.side_effect = lambda: order.append("robot.disconnect")
    dataset = MagicMock(root=tmp_path, num_episodes=0)
    dataset.finalize.side_effect = lambda: order.append("dataset.finalize")
    monkeypatch.setattr(uf_lerobot_record, "make_robot_from_config", lambda c: robot)
    monkeypatch.setattr(uf_lerobot_record, "make_teleoperator_from_config", lambda c: Mock())
    monkeypatch.setattr(uf_lerobot_record, "LeRobotDataset",
                        SimpleNamespace(create=lambda *a, **k: dataset, resume=lambda *a, **k: dataset))

    def keyboard(kb_state, **kwargs):
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    def loop(**kwargs):
        if trigger == "escape":
            kwargs["events"]["exit"] = kwargs["events"]["exit_early"] = True
        else:
            raise ConnectionError("xArm real-time feedback is unavailable or stale.")

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", keyboard)
    monkeypatch.setattr(uf_lerobot_record, "record_loop", loop)
    if trigger == "escape":
        uf_lerobot_record.record(cfg)
    else:
        with pytest.raises(ConnectionError):
            uf_lerobot_record.record(cfg)
    assert order[:2] == ["robot.disconnect", "dataset.finalize"]


@pytest.mark.parametrize("stop_fails", [False, True])
def test_lerobot_trial_saved_with_right_arrow_survives_a_failed_stop(monkeypatch, tmp_path, stop_fails):
    cfg = config(monkeypatch, "xarm7_216_gello.yaml", uf_lerobot_record)
    cfg.display_data = False
    cfg.dataset.root = tmp_path / "ds"
    cfg.dataset.num_episodes = 1
    robot = Mock(cameras={}, action_features={"J1.pos": float}, observation_features={"J1.pos": float})
    robot.name = "uf_robot"
    if stop_fails:
        robot.hold.side_effect = ConnectionError("xArm stop controller failed (SDK code 3).")
    dataset = MagicMock(root=tmp_path, num_episodes=0)
    dataset.has_pending_frames.return_value = True
    monkeypatch.setattr(uf_lerobot_record, "make_robot_from_config", lambda c: robot)
    monkeypatch.setattr(uf_lerobot_record, "make_teleoperator_from_config", lambda c: Mock())
    monkeypatch.setattr(uf_lerobot_record, "LeRobotDataset",
                        SimpleNamespace(create=lambda *a, **k: dataset, resume=lambda *a, **k: dataset))

    def keyboard(kb_state, **kwargs):
        kb_state.set_event("recorded", True)
        return Mock(), kb_state

    def loop(**kwargs):
        kwargs["events"]["exit_early"] = True  # The operator pressed -> : save this trial.

    monkeypatch.setattr(uf_lerobot_record, "register_keyboard_controls", keyboard)
    monkeypatch.setattr(uf_lerobot_record, "record_loop", loop)
    if stop_fails:
        with pytest.raises(ConnectionError):
            uf_lerobot_record.record(cfg)
    else:
        uf_lerobot_record.record(cfg)
    assert dataset.save_episode.call_count == 1, "the trial the operator saved was dropped"
