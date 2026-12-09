# LIRA Lab: xArm7 teleoperation and data collection

Teleoperate the lab's xArm7 arms with a GELLO leader arm or a SpaceMouse, and record trials in the lab's dataset format.

**Start here:** [LIRA Lab xArm7 Guide](guides/liralab-xarm-gello.md). It covers account setup, installation, teleoperation, camera selection, recording, and troubleshooting.

## Profiles

| Profile | Arm | Controller | Setup ID in recordings |
|---|---|---|---|
| [xarm7_216_gello.yaml](config/liralab/xarm7_216_gello.yaml) | Right, `192.168.1.216` | GELLO | `liralab_xarm7_right` |
| [xarm7_216_spacemouse.yaml](config/liralab/xarm7_216_spacemouse.yaml) | Right, `192.168.1.216` | SpaceMouse | `liralab_xarm7_right` |
| [xarm7_239_gello.yaml](config/liralab/xarm7_239_gello.yaml) | Left, `192.168.1.239` | GELLO | `liralab_xarm7_left` |
| [dual_xarm7_gello.yaml](config/liralab/dual_xarm7_gello.yaml) | Both | Two GELLOs | `liralab_dual_xarm7` |

All profiles record lab episodes by default; `--format=lerobot` records a LeRobot dataset instead. The recorder picks the setup from [config/liralab/setups](config/liralab/setups) by the profile's arms.

## Commands

| Command | Purpose |
|---|---|
| `uf-robot-teleop --config_path=PROFILE` | Teleoperate without recording. |
| `uf-camera-preflight --config_path=PROFILE` | Choose the cameras to record; optionally check them. |
| `uf-camera-record --config_path=PROFILE` | Record trials with the chosen cameras. |
| `uf-robot-camera-calibrate --config_path=PROFILE` | Measure an arm's base relative to the cameras (never moves the arm). |
| `uf-episode-inspect PATH` | Check recordings against the dataset format and summarize them; works for any setup. |

The dataset format itself (storage, naming, validation) lives in `src/lerobot_robot_ufactory/episode_format/` and knows nothing about xArm. The xArm adapter is `scripts/_uf_lerobot/episode.py`.

## Tests

The tests use simulated hardware and never open a real arm. On the workstation: `uv pip install -e ".[dev]"`, then `python -m pytest tests`.

## Upstream and license

Based on [xArm-Developer/lerobot_robot_ufactory](https://github.com/xArm-Developer/lerobot_robot_ufactory). Released under [Apache 2.0](LICENSE).
