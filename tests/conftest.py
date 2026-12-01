import pytest

from lerobot_robot_ufactory.robots.uf_robot import uf_robot


@pytest.fixture(autouse=True)
def private_arm_locks(monkeypatch, tmp_path):
    """Keep test arm locks away from the real ones used on the lab computer."""
    monkeypatch.setattr(uf_robot, "ARM_LOCK_DIR", tmp_path)
