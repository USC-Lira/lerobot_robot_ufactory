"""Safety net for running the tests on the lab computer, which can reach the real arms."""

import pytest
import xarm.wrapper

from lerobot_robot_ufactory.robots.uf_robot import uf_robot


def _no_real_arm(*args, **kwargs):
    raise RuntimeError("Tests must not open a real xArm. Patch XArmAPI with a mock in this test.")


@pytest.fixture(autouse=True)
def no_real_hardware(monkeypatch, tmp_path):
    # A test that needs an arm patches XArmAPI itself, replacing this guard.
    monkeypatch.setattr(uf_robot, "XArmAPI", _no_real_arm)
    monkeypatch.setattr(xarm.wrapper, "XArmAPI", _no_real_arm)
    # Keep test arm locks away from the real ones.
    monkeypatch.setattr(uf_robot, "ARM_LOCK_DIR", tmp_path)
