"""One arm, one controller: locks across programs, accounts and within one program."""

import fcntl
import multiprocessing
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot_robot_ufactory.robots.uf_robot import UFRobot, uf_robot
from lerobot_robot_ufactory.robots.uf_robot.uf_robot_config import UFRobotConfig
from lerobot_robot_ufactory.utils import system_lock
from lerobot_robot_ufactory.utils.gello_setup import lock_devices, release_locks


def config(robots, teleops):
    robot = SimpleNamespace(robots=robots) if len(robots) > 1 else robots["arm"]
    teleop = SimpleNamespace(teleops=teleops) if len(teleops) > 1 else teleops.get("arm")
    return SimpleNamespace(robot=robot, teleop=teleop)


def test_a_configuration_naming_one_arm_twice_is_refused():
    cfg = config({"left": SimpleNamespace(robot_ip="192.168.1.216"),
                  "right": SimpleNamespace(robot_ip="192.168.1.216")}, {"arm": None})
    with pytest.raises(ValueError, match="192.168.1.216 more than once"):
        lock_devices(cfg)
    assert system_lock._held == {}


def test_two_robots_in_one_program_cannot_connect_to_the_same_arm(monkeypatch):
    monkeypatch.setattr(uf_robot, "XArmAPI", Mock(return_value=Mock(connected=True, axis=7)))
    monkeypatch.setattr(UFRobot, "configure", lambda self, **kwargs: None)
    first = UFRobot(UFRobotConfig(robot_ip="192.168.1.216", robot_dof=7))
    second = UFRobot(UFRobotConfig(robot_ip="192.168.1.216", robot_dof=7))
    first.connect()
    with pytest.raises(ConnectionError, match="Two robots in this configuration"):
        second.connect()
    first.disconnect()
    assert system_lock._held == {} and UFRobot._connected_ips == set()


def test_an_arm_driven_by_the_teleoperator_is_locked_too():
    cfg = config({"arm": SimpleNamespace()}, {"arm": SimpleNamespace(robot_ip="192.168.1.239")})
    held = lock_devices(cfg)
    assert held == ["xarm-192.168.1.239"]
    release_locks(held)


def _sleep_in_child():
    time.sleep(5)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_helper_does_not_keep_the_devices_locked():
    held = system_lock.acquire_lock("xarm-192.168.1.216")
    helper = multiprocessing.get_context("fork").Process(target=_sleep_in_child)
    helper.start()
    try:
        time.sleep(0.3)
        system_lock.release_lock(held)
        # The helper still runs, yet another program can take the arm now.
        with open(system_lock.lock_path("xarm-192.168.1.216"), "a") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        helper.kill()
        helper.join()
