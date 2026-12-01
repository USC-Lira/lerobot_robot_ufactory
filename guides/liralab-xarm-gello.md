# LIRA Lab xArm7 Guide

How to set up an account, teleoperate the **right xArm7** (`192.168.1.216`) with a **GELLO** leader arm or a **SpaceMouse**, and record trials in the lab's dataset format. The left arm and two-arm setups are covered at the end, under [Other setups](#9-other-setups).

1. [Administrator: once per new lab member](#1-administrator-once-per-new-lab-member)
2. [Install: once per account](#2-install-once-per-account)
3. [Every new terminal](#3-every-new-terminal)
4. [Teleoperate](#4-teleoperate)
5. [Choose cameras](#5-choose-cameras)
6. [Record trials](#6-record-trials)
7. [Where your data goes](#7-where-your-data-goes)
8. [Troubleshooting](#8-troubleshooting)
9. [Other setups](#9-other-setups)

## 1. Administrator: once per new lab member

An existing account with `sudo` runs these on the workstation. Replace `NEW_USER` with the new username.

```bash
sudo adduser NEW_USER
sudo usermod -aG dialout,xarm NEW_USER   # dialout: GELLO USB port. xarm: shared data folder.
```

The new member must log out and back in before the groups take effect.

**First time only:** create the shared data folder. Skip this if `/data/xarm-collection` already exists.

```bash
sudo groupadd xarm
sudo mkdir /data/xarm-collection
sudo chgrp xarm /data/xarm-collection
sudo chmod 2775 /data/xarm-collection    # Group members can write; new files keep the xarm group.
```

> **Current limitation: cameras.** Camera selection and recording use the `usc-camera-preview` project, and so does the live camera preview service. Both are installed in the `peiqi` account (`/home/peiqi/code/usc-camera-preview`), which other accounts cannot read. Until an administrator installs them somewhere every account can use, sections 5 and 6 only work from that account. Teleoperation (section 4) works from any account.

## 2. Install: once per account

From your laptop, log into the workstation:

```bash
ssh -t NEW_USER@10.137.31.180
```

Then install:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mkdir -p ~/code && cd ~/code
git clone https://github.com/USC-Lira/lerobot_robot_ufactory.git
cd lerobot_robot_ufactory
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu -e ".[gello,spacemouse]" "lerobot[intelrealsense]==0.6.1"
echo 'export UF_COLLECTION_ROOT=/data/xarm-collection' >> ~/.bashrc
```

Check the result in a new terminal:

```bash
id                          # The list must include dialout and xarm.
echo "$UF_COLLECTION_ROOT"  # Must print /data/xarm-collection.
```

**GELLO only:** tell the profile which USB port your leader uses.

1. Plug in the GELLO leader and run `ls -l /dev/serial/by-id/`.
2. Open `config/liralab/xarm7_216_gello.yaml`.
3. Replace `/dev/serial/by-id/REPLACE_GELLO_216` with the full path you saw, for example `/dev/serial/by-id/usb-FTDI_..._FT8ISRWA-if00-port0`. Identify the leader by its label; do not rely on `/dev/ttyUSB0` numbering.

## 3. Every new terminal

Run robot commands in a terminal **on the workstation's own desktop**, next to the arm. While a robot command runs, the desktop reads the keys globally: **Space**, the arrows and **Esc** count even when typed in another window, so do not type elsewhere.

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
CFG=config/liralab/xarm7_216_gello.yaml          # GELLO
# CFG=config/liralab/xarm7_216_spacemouse.yaml   # SpaceMouse
```

All commands below use `$CFG`.

## 4. Teleoperate

Before starting, check these:

- The right arm is powered on and nothing is in its workspace.
- The emergency stop is within reach.
- GELLO: the leader is powered, its trigger is released, and you are holding it still.
- SpaceMouse: it is plugged in and you are not touching it.

```bash
uf-robot-teleop --config_path="$CFG"
```

| Key | What it does |
|---|---|
| **Enter** (at the first prompt) | Enables the arm and opens the gripper. The arm stays where it is. |
| **Space** | Starts tracking. Press again to pause; the arm stops immediately. |
| **←** | Pauses and re-initializes the arm at the next **Space**. Use it after a controller error. |
| **Esc** | Stops the arm and exits. |

- **GELLO:** at start, the arm takes the leader's current pose as its reference, so it does not jump. It then follows the leader at up to 10°/s. The trigger closes the gripper. The first time you use a leader, move one joint at a time. If an arm joint turns the opposite way, flip that joint's entry in `joint_signs` in `$CFG`.
- **SpaceMouse:** push or twist to move along the fixed robot-base axes, and let go to stop. Hold the left button to open the gripper and the right button to close it.

## 5. Choose cameras

Run this once per account, and again whenever cameras are moved, replugged or replaced. Exit teleoperation first.

```bash
uf-camera-preflight --config_path="$CFG"
```

1. The program lists the cameras. Type the ones to record, for example `2,3,6`. The dataset format accepts the calibrated cameras **1, 2, 3 and 6**.
2. It asks two optional questions. Press Enter to skip either one, or type `y` to run it.
   - *Stability check:* streams the selected cameras for 30 seconds.
   - *Board check:* hold the ChArUco board (25 mm, markers 35–69) still where every selected camera can see it. This checks that the saved camera positions still match.
3. It saves your selection. Recording reuses it until you run preflight again.

| Result | Meaning | What to do |
|---|---|---|
| `PASS` | The check succeeded. | Nothing. |
| `SKIPPED` | You skipped the check. | Nothing, unless you suspect a problem. |
| `WARN` | Low frame rate, gaps or timeouts. | Read the numbers; reseat the camera's cable if they look bad. |
| `UNKNOWN` | No conclusion, for example the board was not visible. | Repeat the board check, or skip it. |
| `FAIL` | Camera fault, or the cameras have moved since calibration. | Fix it and run preflight again. Recording refuses a failed board check. |

Camera 2 runs at 15 fps. If you select it, control and recording run at 15 Hz; otherwise they run at 30 Hz.

## 6. Record trials

Exit teleoperation first.

```bash
uf-camera-record --config_path="$CFG"
```

1. Press **Enter** at the safety prompt.
2. Choose your name from the user list, or type `N` to add yourself.
3. Choose a task, or type `N` to add one. A task has a short name and an instruction sentence.
4. Press **Space** to start a trial. GELLO: the gripper opens, then the arm keeps its pose and starts following the leader.
5. Perform the task. End the trial with **→**. It also ends by itself after 60 seconds.
6. Answer the two questions. The arm has already stopped.
   - `Episode outcome (success/fail):` type `s` or `f`.
   - `Keep the episode? [Y/n]:` press Enter to keep it, or type `n` to delete it. Failed trials are worth keeping.
7. Press **Space** for the next trial. Press **Esc** when you are done; it asks about the current trial, then ends the session.

| Key | During a trial |
|---|---|
| **→** | End the trial. |
| **←** | End the trial and suggest deleting it. |
| **Esc** | End the trial, ask whether to keep it, and finish the session. |
| **Ctrl+C** | Emergency exit. Stops the arm and does not save the current trial. |

- A session is one user doing one task. To switch user or task, press **Esc** and run the command again.
- If a camera or the arm fails during a trial, the arm stops. You can keep the recorded part as a failed trial, and then the program exits.
- If a camera recorded nothing, the trial can only be kept as `fail`.
- The profile allows up to 50 kept trials per session and 60 seconds per trial. To change these, edit `num_episodes` and `episode_time_s` in `$CFG`.

## 7. Where your data goes

```text
/data/xarm-collection/
  users.json, tasks.json                     # Shared lists of users and tasks
  liralab_xarm7_right__<time>__<id>/          # One folder per session
    session.json
    episodes/
      episode_000000/                         # One folder per kept trial
        metadata.json                         # Who, what task, outcome, calibration, units
        trajectory.h5                         # Robot states, commands and timestamps
        videos/external_1.mp4 ...             # One video per camera
    failed_saves/                             # Only if saving a kept trial failed
```

Each `episode_*` folder is complete on its own, so you can copy it anywhere. The disk is shared and nearly full; check the free space with `df -h /data` before a long session.

## 8. Troubleshooting

| Message | What to do |
|---|---|
| `xArm ... is already in use by another teleoperation or recording program` | Another program has the arm, possibly in another account. Close it. |
| `Another xArm camera preflight or recording is already running` | Wait for it to finish, or close it. |
| `The camera preview is running, but not as this account's ... service` | Ask the preview's owner (currently `peiqi`) to stop it. See the limitation in section 1. |
| `Calibration Python was not found` | This account cannot reach the camera project. See the limitation in section 1. |
| `The collection folder ... does not exist` | An administrator creates it. See section 1. |
| `Your account cannot write to ...` | Ask an administrator to add you to the `xarm` group, then log out and back in. |
| `Set teleop.port ...` | Set the GELLO port. See section 2. |
| `No saved camera selection` or `Saved cameras are not connected` | Reconnect the camera, or run `uf-camera-preflight` again. |
| `Controller Error code` or the arm will not enable | Open xArm Studio at `http://192.168.1.216:18333`, clear the error, then retry. |

## 9. Other setups

**Left arm (`.239`) or both arms.** These use GELLO with the original LeRobot dataset format.

- Profiles: `config/liralab/xarm7_239_gello.yaml` and `config/liralab/dual_xarm7_gello.yaml`.
- Set each leader's port as in section 2. In the two-arm profile, the second leader is currently unplugged.
- In the profile, set `dataset.root`, `dataset.repo_id` and `dataset.single_task`, then run:

```bash
uf-camera-preflight --config_path="$CFG"
uf-camera-record --config_path="$CFG" --format=lerobot            # New dataset
uf-camera-record --config_path="$CFG" --format=lerobot --resume   # Add to it
```

In this format, **→** saves the trial and **←** discards it.

**Another gripper.** The lab dataset format supports only the UFACTORY xArm Gripper (`gripper_type: 1`). For other tools, set `gripper_type` to match and use `--format=lerobot`.

**More options:**

- `uf-camera-preflight --list` lists cameras without changing anything.
- `--cameras=2,3,6`, `--check-streams` / `--skip-streams` and `--check-board` / `--skip-board` let preflight run without questions.
- `--collection-root=PATH` overrides `UF_COLLECTION_ROOT` for one run.
- `uf-robot-teleop --config_path="$CFG" --check-config` checks a profile's structure. It does not open hardware or check the GELLO port.
- Preflight and recording reports are saved under `~/.local/state/xarm-preflight/`.
