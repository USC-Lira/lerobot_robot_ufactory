# LIRA Lab xArm7 Guide

How to set up an account, teleoperate the **right xArm7** (`192.168.1.216`) with a **GELLO** leader arm or a **SpaceMouse**, and record trials in the lab's dataset format. The left arm and two-arm setups work the same way; see [Other setups](#10-other-setups).

1. [Administrator setup](#1-administrator-setup)
2. [Install: once per account](#2-install-once-per-account)
3. [Every new terminal](#3-every-new-terminal)
4. [Teleoperate](#4-teleoperate)
5. [Choose cameras](#5-choose-cameras)
6. [Calibrate the arm to the cameras](#6-calibrate-the-arm-to-the-cameras)
7. [Record trials](#7-record-trials)
8. [Where your data goes](#8-where-your-data-goes)
9. [Troubleshooting](#9-troubleshooting)
10. [Other setups](#10-other-setups)

## 1. Administrator setup

An account with `sudo` runs these on the workstation.

**Once per workstation.** Skip this if `/data/xarm-collection` already exists.

```bash
sudo groupadd xarm                        # Members may write to the shared data folder.
sudo mkdir /data/xarm-collection
sudo chgrp xarm /data/xarm-collection
sudo chmod 2775 /data/xarm-collection     # New files keep the xarm group.
sudo apt-get install -y spacenavd libspnav-dev && sudo systemctl enable --now spacenavd   # SpaceMouse
```

**Once per new lab member.** Replace `NEW_USER` with their username.

```bash
sudo adduser NEW_USER
sudo usermod -aG dialout,xarm NEW_USER    # dialout: GELLO USB port. xarm: shared data folder.
```

An account that is already logged in must log out and back in before the new groups apply.

Cameras need more setup; see the note at the top of [section 5](#5-choose-cameras).

## 2. Install: once per account

You need the USC network or the USC VPN. From your laptop, log into the workstation with your username:

```bash
ssh YOUR_USERNAME@10.137.31.180
```

Install:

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

Check in a new terminal:

```bash
id                          # Must list dialout and xarm.
echo "$UF_COLLECTION_ROOT"  # Must print /data/xarm-collection.
```

The GELLO profile already points to the right arm's leader (USB adapter `FT8ISRWA`). If you use a different leader, run `ls -l /dev/serial/by-id/`, unplug and replug the leader to see which entry it is, and put that path in `teleop.port` in `config/liralab/xarm7_216_gello.yaml`.

## 3. Every new terminal

Log in to the **workstation's own desktop with your account** (use *Switch User* if someone else is logged in), so you are next to the arm. Open a terminal there:

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
CFG=config/liralab/xarm7_216_gello.yaml          # GELLO
# CFG=config/liralab/xarm7_216_spacemouse.yaml   # SpaceMouse
```

While a robot command runs, **Space**, **Esc** and the arrow keys control the robot even when another window has focus, so don't type anywhere else.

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

- **GELLO:** every time tracking starts, the arm takes the leader's current pose as its reference, so it does not jump. It then follows the leader at up to 10°/s, and the trigger closes the gripper. The first time you use a leader, move one joint at a time. If an arm joint turns the opposite way, change that joint's `1` to `-1` in `teleop.joint_signs` in `$CFG`, then restart.
- **SpaceMouse:** push or twist to move along the fixed robot-base axes (up to 50 mm/s and 15°/s), and let go to stop. Hold the left button to open the gripper and the right button to close it.

## 5. Choose cameras

> **Today only the `peiqi` account can choose cameras and record.** The camera tools and the live camera preview are installed in that account's home folder, which other accounts cannot read. Other accounts can teleoperate (section 4). An administrator has to install the camera project (`usc-camera-preview`) somewhere all accounts can read before this changes.

Run this once per account, and again whenever cameras are moved, replugged or replaced:

```bash
uf-camera-preflight --config_path="$CFG"
```

1. The program lists the cameras. Press Enter to accept the cameras shown in brackets, or type a list such as `2,3,6`. Choose only from **1, 2, 3 and 6**: these are calibrated, and recording refuses the others.
2. It asks two optional questions. Press Enter to skip either one, or type `y` to run it.
   - *Stability check:* streams the selected cameras for 30 seconds.
   - *Board check:* hold the ChArUco board (25 mm, markers 35–69) still where every selected camera can see it, and press Enter when asked. This checks that the cameras haven't moved since calibration.
3. If the board check did not pass, it asks `Save this selection for RGB recording? [y/N]`. Type `y` to record anyway, or press Enter to stop and fix the problem.
4. Recording reuses the saved selection until you run preflight again. A failed or cancelled preflight also replaces it.

| Result | Meaning | What to do |
|---|---|---|
| `WARN` | Low frame rate, gaps or timeouts. | Read the numbers; reseat the camera's cable if they look bad. |
| `UNKNOWN` | No conclusion, for example the board was not visible. | Repeat the board check, or type `y` at the save question. |
| `FAIL` | Camera fault, or the cameras have moved since calibration. | Fix it and run preflight again. Recording refuses a failed board check. |

`PASS` and `SKIPPED` need no action. Camera 2 runs at 15 fps; if you select it, control and recording run at 15 Hz, otherwise at 30 Hz.

## 6. Calibrate the arm to the cameras

Recordings store where the cameras are relative to the robot base, so that pixels can be related to robot poses. This needs one measurement per arm, repeated whenever the arm or a camera is moved, after the cameras are recalibrated, or after the controller's world offset is changed in xArm Studio. Until it is done, recording still works, and each recording states that this link is unresolved.

You need the camera calibration's ChArUco board (A4, 25 mm squares, markers 35–69) fixed **rigidly** to the gripper, for example flat on a stiff plate that the closed gripper holds. It must not slip or bend while you move the arm.

1. Terminal 1: start teleoperation (section 4). Do not press the GELLO trigger during the calibration: the gripper holds the board. You can also move the arm with xArm Studio instead.
2. Terminal 2, with the same `CFG`:

   ```bash
   uf-robot-camera-calibrate --config_path="$CFG" --cameras=2,3,6
   ```

   This program never moves the arm. It only reads the pose the arm reports.
3. Move the board where at least one camera sees it, press **Space** in terminal 1 so the arm stops, then press **Enter** in terminal 2. A sample is kept only if the arm and the board stayed still and a camera saw at least 12 board corners.
4. Take 12 to 20 samples. Tilt the board by about 30° in different directions (around different axes, not only one), and cover the area where your tasks happen. `u` removes the last sample.
5. Type `q`. The program prints its accuracy checks:

| Check | Passes when |
|---|---|
| reprojection | The fitted corners land within 2 px RMS of the detected ones. |
| held-out accuracy | Each sample, predicted from all the others, lands within 4 px (95%). |
| rotation range, rotation axes | The board was tilted by at least 30°, around more than one axis. |
| plausible board mount | The board is within 0.5 m of the tool point. |

If every check passes, answer `y` to install the result as `config/liralab/calibration/robot_camera_arm216.json`. Commit and push that file so other accounts get it. Recordings from then on include the transform. If a check fails, the result is not installed: take more varied samples, or fix the board mount, and run the program again. Every run keeps its images and a report under `~/.local/state/xarm-preflight/robot-camera/`; `--solve-only=FOLDER` recomputes a run without new samples.

## 7. Record trials

Exit teleoperation first: only one program can control the arm at a time. The program calls a trial an *episode*.

```bash
uf-camera-record --config_path="$CFG"
```

1. Press **Enter** at the safety prompt.
2. Choose your name from the user list, or type `N` to add yourself.
3. Choose a task, or type `N` to add one. A task has a short name and an instruction sentence.
4. Press **Space** to start a trial. GELLO: the gripper opens, then the arm starts following the leader.
5. Perform the task. End the trial with **→**. It also ends by itself after 60 seconds.
6. Answer the two questions. The arm has already stopped.
   - `Episode outcome (success/fail):` type `s` or `f`.
   - `Keep the episode? [Y/n]:` press Enter to keep it, or type `n` to delete it. Failed trials are worth keeping.
7. Press **Space** for the next trial, or **Esc** to finish.

| Key | During a trial |
|---|---|
| **→** | End the trial. |
| **←** | End the trial and suggest deleting it. |
| **Esc** | End the trial, ask whether to keep it, and finish. |
| **Ctrl+C** (in the terminal) | Quit at once; the current trial is not saved. For an emergency, use the red stop button. |

- A session is one user doing one task. To switch user or task, finish with **Esc** and run the command again.
- If a camera or the arm fails during a trial, the arm stops. You can keep the recorded part as a failed trial, and then the program exits.
- If a camera recorded nothing, the trial can only be kept as `fail`.
- A session allows up to 50 kept trials of up to 60 seconds each. To change this, edit `num_episodes` and `episode_time_s` in `$CFG`.
- If you keep no trial, the program removes the empty session folder.

## 8. Where your data goes

```text
/data/xarm-collection/
  users.json, tasks.json                     # Shared lists of users and tasks
  liralab_xarm7_right__<time>__<id>/          # One folder per session: <setup>__<UTC time>__<random id>
    session.json
    episodes/
      episode_000000/                         # One folder per kept trial
        metadata.json                         # Who, what task, outcome, calibration, units
        trajectory.h5                         # Robot states, commands and timestamps
        videos/external_1.mp4 ...             # One video per camera
    failed_saves/                             # Only if saving a kept trial failed
```

- Video names: camera 1 is `external_0`, camera 2 is `external_1`, camera 3 is `external_2` and camera 6 is `external_3`.
- Each `episode_*` folder is complete on its own, so you can copy it anywhere.
- The disk is shared and nearly full. Check the free space with `df -h /data` before a long session.

**Check recordings.** This checks every session and trial against the dataset format and lists what was recorded. It works for recordings from any setup.

```bash
uf-episode-inspect /data/xarm-collection                 # Everything
uf-episode-inspect /data/xarm-collection/<session>       # One session
uf-episode-inspect <episode folder> --json               # One trial, as JSON
```

`OK` lines may carry warnings, for example `no calibrated transform from robot_base to camera_rig_reference` (section 6 not done yet) or dropped camera frames. `INVALID` lines and `PROBLEM` lines need attention; the command then exits with status 1.

## 9. Troubleshooting

| Message | What to do |
|---|---|
| `set teleop.port ...` | Plug in and power the GELLO leader. If it still fails, set its port (end of section 2). |
| `no read/write permission for ...; check dialout membership` | Ask an administrator to add you to `dialout`, then log out and back in. |
| `No GELLO motor replies` | Switch on the leader's power supply and check its motor cables. |
| `Connect exactly one 3Dconnexion SpaceMouse` | Plug in one SpaceMouse (and only one). |
| `xArm ...` or `GELLO ... is already in use by another teleoperation or recording program` | Another program is using the arm or the leader, possibly in another account. Close it. |
| `Another xArm camera preflight or recording is already running` | Wait for it to finish, or close it. |
| `The camera preview is running, but not as this account's ... service` | Ask the preview's owner (`peiqi`) to stop it. See the note in section 5. |
| `Calibration Python was not found` | This account cannot reach the camera tools. See the note in section 5. |
| `No saved camera selection`, `Saved cameras are not connected` or `The latest preflight did not prepare a usable selection` | Reconnect the cameras if needed, then run `uf-camera-preflight` again. |
| `The collection folder ... does not exist` | An administrator creates it (section 1). |
| `Your account cannot write to ...` | Ask an administrator to add you to the `xarm` group, then log out and back in. |
| `Controller Error code`, or the arm will not enable | Open xArm Studio at `http://192.168.1.216:18333`, clear the error, then retry. |
| `No setup file describes exactly these arms` | The profile's arm IDs or addresses match no file in `config/liralab/setups/`. Fix the profile, or add a setup file (section 10). |
| `robot-camera calibration not yet measured` (a warning) | Recording works; do section 6 to add the robot-to-camera transform. |

## 10. Other setups

**Left arm (`.239`) or both arms.** These record in the same dataset format, with GELLO.

1. Set each leader's port in the profile (see the end of section 2).
2. Run section 5 and section 7 with the profile below. The recorder picks the matching setup by itself; its ID starts the session folder name.
3. Calibrate each arm to the cameras (section 6). For the two-arm profile, add `--arm=arm216` or `--arm=arm239`. Both setups share each arm's measurement.

```bash
CFG=config/liralab/xarm7_239_gello.yaml            # Left arm: setup liralab_xarm7_left
# CFG=config/liralab/dual_xarm7_gello.yaml         # Both arms: setup liralab_dual_xarm7
```

With both arms, the recorded parts are named by side: `right_arm`, `right_gripper`, `left_arm` and `left_gripper`.

**Setup files.** Each physical setup has a file in `config/liralab/setups/`: its ID, its arms (ID and address), the names of its recorded parts, its cameras and its robot-camera calibration file. A new xArm7 setup with the UFACTORY gripper needs only a new file there, named after its `setup_id`; copy an existing one.

**The original LeRobot format.** Add `--format=lerobot` to `uf-camera-record`, and set `dataset.root`, `dataset.repo_id` and `dataset.single_task` in the profile; `--resume` adds to an existing dataset. In this format **→** saves the trial, **←** discards it, and **Esc** discards the trial in progress and exits.

**Another gripper.** The lab dataset format supports only the UFACTORY xArm Gripper (`gripper_type: 1`). For other tools, set `gripper_type` to match and use `--format=lerobot`.

**More options:**

- `uf-camera-preflight --list` lists cameras without changing anything.
- `--cameras=2,3,6`, `--check-streams` / `--skip-streams` and `--check-board` / `--skip-board` let preflight run without questions.
- `--collection-root=PATH` overrides `UF_COLLECTION_ROOT` for one run.
- `uf-robot-teleop --config_path="$CFG" --check-config` checks a profile's structure. It does not open hardware or check the GELLO port.
- Preflight and recording reports are saved under `~/.local/state/xarm-preflight/`.
