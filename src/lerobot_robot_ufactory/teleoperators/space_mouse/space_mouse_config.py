#!/usr/bin/env python

# Copyright 2025 UFACTORY Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass

from lerobot.teleoperators import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("uf::spacemouse_teleop")
@dataclass
class SpaceMouseTeleopConfig(TeleoperatorConfig):
    max_value: int = 300
    deadzone: tuple = (0.08, 0.08, 0.08, 0.08, 0.08, 0.08)
    use_gripper: bool = False
    frequency: int = 10 # hz
    max_pos_speed: int = 50 # mm/s
    max_rot_speed: float = 15.0 # degrees/s
    gripper_speed: float = 0.5 # normalized full strokes/s
    input_timeout_s: float = 0.25

    def __post_init__(self):
        self.id = 'spacemouse_teleop' if self.id is None else self.id
        if self.max_value <= 0 or self.frequency <= 0 or self.input_timeout_s <= 0:
            raise ValueError("SpaceMouse input scale, frequency and timeout must be positive.")
        if min(self.max_pos_speed, self.max_rot_speed, self.gripper_speed) < 0:
            raise ValueError("SpaceMouse speeds must be nonnegative.")
        if len(self.deadzone) != 6 or any(not 0 <= value < 1 for value in self.deadzone):
            raise ValueError("SpaceMouse deadzone requires six normalized values in [0, 1).")
