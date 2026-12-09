#!/usr/bin/env python

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from lerobot.robots import Robot
from .multiple_uf_robot_config import MultipleUFRobotConfig
from .uf_robot import UFRobot


class MultipleUFRobot(Robot):
    _action_stop_sentinel = object()

    config_class = MultipleUFRobotConfig
    name = "UFACTORY Multiple Robot"

    def __init__(self, config: MultipleUFRobotConfig):
        super().__init__(config)
        self.config = config
        self._is_async_connect = config.async_connect
        self._is_async_configure = config.async_configure
        self._is_async_action = config.async_action
        self.robots = {}
        self.action_queues = {}
        self.action_threads = {}
        for key, robot_config in self.config.robots.items():
            robot_config.cameras_args = self.config.cameras_args
            robot = UFRobot(robot_config, prefix=key)
            self.robots[key] = robot
            if self._is_async_action:
                action_queue = queue.Queue()
                self.action_queues[key] = action_queue
                action_thread = threading.Thread(target=self.run_action_loop, args=(action_queue, robot), daemon=True)
                self.action_threads[key] = action_thread
                # action_thread.start()
        self.cameras = {}
        for robot in self.robots.values():
            self.cameras.update(robot.cameras)

    # Episode recording reads each arm's samples after every observation and command.
    @property
    def capture_episode_signals(self) -> bool:
        return all(robot.capture_episode_signals for robot in self.robots.values())

    @capture_episode_signals.setter
    def capture_episode_signals(self, value: bool) -> None:
        if value and self._is_async_action:
            raise ValueError("Episode recording needs async_action: false, so each command is recorded in its step.")
        for robot in self.robots.values():
            robot.capture_episode_signals = value

    @property
    def observation_samples(self) -> dict:
        return {key: sample for robot in self.robots.values() for key, sample in robot.observation_samples.items()}

    @property
    def action_samples(self) -> dict:
        return {key: sample for robot in self.robots.values() for key, sample in robot.action_samples.items()}

    def run_action_loop(self, action_queue: queue.Queue, robot: Robot):
        while robot.is_connected:
            try:
                action = action_queue.get(timeout=0.5)
                if action is self._action_stop_sentinel:
                    break
                robot.send_action(action)
            except queue.Empty:
                continue

    @property
    def observation_features(self) -> dict:
        observation_features = {}
        for robot in self.robots.values():
            observation_features.update(robot.observation_features)
        return observation_features

    @property
    def action_features(self) -> dict:
        action_features = {}
        for robot in self.robots.values():
            action_features.update(robot.action_features)
        return action_features

    @property
    def is_connected(self) -> bool:
        return all(robot.is_connected for robot in self.robots.values())

    @property
    def is_calibrated(self) -> bool:
        return all(robot.is_calibrated for robot in self.robots.values())

    def connect(self, calibrate: bool = True) -> None:
        try:
            if self._is_async_connect:
                with ThreadPoolExecutor(max_workers=len(self.robots)) as pool:
                    futures = [pool.submit(robot.connect, calibrate=calibrate)
                               for robot in self.robots.values()]
                    for future in futures:
                        future.result()
            else:
                for robot in self.robots.values():
                    robot.connect(calibrate=calibrate)
            if self._is_async_action:
                for thread in self.action_threads.values():
                    thread.start()
        except BaseException:
            self.disconnect()
            raise

    def calibrate(self) -> None:
        for robot in self.robots.values():
            robot.calibrate()

    def configure(self, *, stop_requested=None) -> None:
        if self._is_async_configure:
            with ThreadPoolExecutor(max_workers=len(self.robots)) as pool:
                futures = [pool.submit(robot.configure, stop_requested=stop_requested)
                           for robot in self.robots.values()]
                for future in futures:
                    future.result()
        else:
            for robot in self.robots.values():
                if stop_requested and stop_requested():
                    return
                robot.configure(stop_requested=stop_requested)

    def hold(self) -> None:
        """Stop every arm, even if stopping one of them fails."""
        errors = []
        for robot in self.robots.values():
            try:
                robot.hold()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def enable_motion(self) -> None:
        for robot in self.robots.values():
            robot.enable_motion()

    def disconnect(self) -> None:
        if self._is_async_action:
            for key in self.robots:
                self.action_queues[key].put(self._action_stop_sentinel)
            for thread in self.action_threads.values():
                if thread.is_alive():
                    thread.join(timeout=2.0)
        from lerobot_robot_ufactory.utils.gello_setup import close_devices
        close_devices(*self.robots.values())

    def get_observation(self) -> dict[str, Any]:    
        observations = {}
        for robot in self.robots.values():
            observations.update(robot.get_observation())
        return observations

    def send_action(self, action: dict[str, Any], *, stop_requested=None) -> dict[str, Any]:
        if self._is_async_action:
            if stop_requested is not None:
                raise ValueError("A cancellable command needs async_action: false.")
            for key in self.robots:
                action_subset = {k: v for k, v in action.items() if k.startswith(f"{key}.")}
                self.action_queues[key].put(action_subset)
        else:
            for robot in self.robots.values():
                robot.action_samples = {}  # An arm skipped after a stop has no command this step.
            for key, robot in self.robots.items():
                if stop_requested and stop_requested():
                    break
                action_subset = {k: v for k, v in action.items() if k.startswith(f"{key}.")}
                robot.send_action(action_subset, stop_requested=stop_requested)
        return action
