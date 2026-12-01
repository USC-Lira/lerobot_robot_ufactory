"""Safety net for running the tests on the lab computer, which can reach the real arms."""

import pytest
import xarm.wrapper

from lerobot_robot_ufactory.robots.uf_robot import uf_robot
from lerobot_robot_ufactory.utils import system_lock


def _no_real_arm(*args, **kwargs):
    raise RuntimeError("Tests must not open a real xArm. Patch XArmAPI with a mock in this test.")


@pytest.fixture(autouse=True)
def no_real_hardware(monkeypatch, tmp_path):
    # A test that needs an arm patches XArmAPI itself, replacing this guard.
    monkeypatch.setattr(uf_robot, "XArmAPI", _no_real_arm)
    monkeypatch.setattr(xarm.wrapper, "XArmAPI", _no_real_arm)
    # Keep test locks away from the real ones used on the lab computer.
    monkeypatch.setattr(system_lock, "LOCK_DIR", tmp_path)
    monkeypatch.setattr(system_lock, "_held", {})
    monkeypatch.setattr(uf_robot.UFRobot, "_connected_ips", set())
