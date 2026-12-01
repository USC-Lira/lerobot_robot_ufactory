# LIRA Lab: xArm7 + GELLO

## Create the account (administrator)

An existing sudo user runs these on the workstation. Replace `YOUR_USERNAME` with the new username:

```bash
sudo adduser YOUR_USERNAME
sudo usermod -aG dialout YOUR_USERNAME
```

Log into the new account after the group is assigned. If it was already logged in, log out and back in.

## Connect and install

```bash
ssh -t YOUR_USERNAME@10.137.31.180
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mkdir -p ~/code
cd ~/code
git clone https://github.com/USC-Lira/lerobot_robot_ufactory.git
cd lerobot_robot_ufactory
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu -e ".[gello]" "lerobot[intelrealsense]==0.6.1"
```

For each new terminal, run `cd ~/code/lerobot_robot_ufactory` and `source .venv/bin/activate`.

## Choose and configure

- Arm `.216`: `config/liralab/xarm7_216_gello.yaml`
- Arm `.239`: `config/liralab/xarm7_239_gello.yaml`
- Both arms: `config/liralab/dual_xarm7_gello.yaml`

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
ls -l /dev/serial/by-id/
CFG=config/liralab/dual_xarm7_gello.yaml
vim "$CFG" # i: edit; Esc, :wq, Enter: save and exit.
```

Replace each `REPLACE_GELLO_*` path with the corresponding leader's full USB path. Identify the physical pairing onsite; do not assign leaders by `/dev/ttyUSB0` numbering. Known adapter serial: `FT8ISRWA`. The second GELLO is currently unplugged.

Set `gripper_type` for the tool currently mounted on each arm, and verify each joint direction (`joint_signs`). Keep `robot.start_joints: null`: the arm stays at its current pose during initialization; Space aligns the leader to that pose. The configured joint speed is 10°/s. Initialization can still open attached grippers.

```bash
uf-robot-teleop --config_path="$CFG" --check-config
uf-lerobot-record --config_path="$CFG" --check-config
```

These checks do not open any hardware or verify physical pairing.

## Operate onsite

Power both required GELLOs, release their triggers, and hold them still. Clear the workspace and keep the emergency stop accessible. Use a workstation desktop terminal for keyboard controls.

```bash
uf-robot-teleop --config_path="$CFG"
```

Enter enables the selected arms and initializes/opens grippers. **Space** starts/pauses tracking; **Esc** stops and exits. Test one joint at a time before collecting data. Exit teleoperation first.

Use camera preflight below to select views before recording. The episode format supports the right xArm7 with GELLO or [SpaceMouse](liralab-xarm-spacemouse.md). Use `--format=lerobot` for the left or dual GELLO profiles.

The original profiles use D455 `035622251296` and D415 `217222067304` at 640×480/30 fps. Preflight generates a separate 1280×720 configuration; it never overwrites these profiles. Dual recording opens each shared camera once.

## Select cameras once; record many times

On the configured USC workstation, activate the existing environment and set the controller profile:

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
CFG=config/liralab/xarm7_216_gello.yaml
```

### Preflight: once per camera setup

```bash
uf-camera-preflight --config_path="$CFG"
```

The program lists physically connected cameras and remembers the views you select, for example `2,3,6`. After selection it asks two independent questions:

```text
Run the 30-second stability check? [y/N]:
Check saved extrinsics with the ChArUco board? [y/N]:
```

Press Enter to skip either check, or `y` to run it. Selecting views alone does not open camera streams or pause preview; it confirms physical presence, not streaming stability. Skipped checks are recorded as `SKIPPED`, never as passed.

For the optional board check, hold the existing 25 mm ChArUco board (ID35–69) still in the shared view when prompted. Remove it afterward. Factory intrinsics are trusted; the check verifies the saved camera-to-camera extrinsics without refitting them. This does not verify camera-to-robot hand-eye calibration.

- Stream `WARN`: inspect the reported frame rate, timeouts and longest gap.
- Stream `FAIL`: fix the camera fault and rerun before recording.
- Extrinsics `UNKNOWN`: no conclusion, for example the board is not visible or a selected view has no saved extrinsics.
- Extrinsics `FAIL`: inspect board placement and camera mounts; persistent failure requires recalibration before using multi-camera geometry.

If a requested board check returns `FAIL` or `UNKNOWN`, the selection prompt lets you keep those views. The episode format requires resolving a `FAIL` before recording. For `UNKNOWN` or `SKIPPED`, the episode records that status alongside the archived transforms. A failed or cancelled preflight cannot silently reuse an older successful result.

To inspect devices only:

```bash
uf-camera-preflight --list
```

For unattended selection, use `--cameras=2,3,6`. Add `--check-streams` and/or `--check-board` to request checks, or `--skip-streams` and/or `--skip-board` to explicitly skip them. Without an interactive terminal, unspecified checks are skipped. `--seconds` changes the stability test duration; `--allow-unverified-calibration` accepts unverified geometry when a requested board check cannot pass.

### Recording: repeat as needed

Exit teleoperation first. Set a collection root shared by both controllers and all operators on the station. The lab maintainer supplies the path and configures group write access, group inheritance and a default group-write ACL.

```bash
export UF_COLLECTION_ROOT=/path/to/shared/xarm-collection
uf-camera-record --config_path="$CFG"
```

Use `--collection-root` to override the environment setting. On startup choose or add a user and task. Every invocation creates a session under the shared root. `dataset.num_episodes` and `dataset.episode_time_s` set the number of kept trials and the time limit per trial.

- **Space** starts after initialization. **Right** ends the trial early. **Left** ends it with a default of discard. **Esc** exits and cancels the current trial.
- At the end of a trial, enter its outcome and choose whether to keep it. Wait for **save finish** before starting the next trial. Failed trials can be kept. If a view captured no frames, the episode lists it in `missing_rgb` and saves the streams that were recorded. When a device disconnects during recording, control stops and the collector lets you keep the recorded portion as a failed trial before exiting.
- Review the HDF5 and metadata in `<collection root>/<session ID>/episodes/episode_000000/`. Open RGB recordings in its `videos/` folder. The episode directory can be copied on its own.

Episode recording accepts the calibrated fixed cameras 1, 2, 3 and 6 at 1280×720. It uses the saved camera selection, stores the actual RGB intrinsics and verified archived transforms, and reports the last board check status. If the board check failed, resolve the calibration issue and repeat preflight. Video keeps each camera's own frame rate. The HDF5 timestamp source marks each frame that used host receipt time, and the metadata reports capture gaps. The control loop uses 15 Hz when camera 2 is selected, otherwise 30 Hz.

For the LeRobot workflow, edit `dataset.root`, `dataset.repo_id` and `dataset.single_task` in the profile. To append, keep the previous destination and camera selection:

```bash
uf-camera-record --config_path="$CFG" --format=lerobot
uf-camera-record --config_path="$CFG" --format=lerobot --resume
```

Repeat preflight when you change the camera selection, reconnect devices, move a mount or investigate a stream issue.

### Workstation integration

The existing `~/code/usc-camera-preview` project supplies inventory, the calibration archive and calibration environment. Both commands use its pinned, checksummed RSUSB SDK. Use the same `--preview-root`, `--calibration-python` and `--state-dir` overrides for both commands if needed. Install the updated commands and their HDF5 dependency in the existing environment with `uv pip install --torch-backend cpu -e .`.

Preflight reports are saved under `~/.local/state/xarm-preflight/runs/`; recording configurations and reports are under `recordings/`. Reports distinguish completed, skipped, failed and cancelled checks. The preview service must be idle before a camera check or recording takes ownership of it. Its prior running/stopped state is restored after completion, cancellation or error.

Episode videos use H.264 with the encoder settings stored in episode metadata.

## Validation status

Historical setup checks tested GELLO `FT8ISRWA` joint reads and both cameras. Offline tests saved and resumed a two-camera synthetic dataset. At that time `.216` was unreachable and `.239` returned gripper communication error C19; those historical observations are not a current robot-health check.

Camera preflight validation on 2026-11-16: 71 workstation tests passed (including current GELLO and SpaceMouse regressions), plus 42 camera capture/geometry tests and the existing calibration checks. Cameras 2/3/6 passed a concurrent 30-second recording-driver stream test at approximately 14.88/29.98/29.98 fps with no read timeouts. Real camera-only LeRobot datasets for cameras 2/3 (15 fps, 30 frames/view) and 3/6 (30 fps, 60 frames/view) contained only selected views and decoded fully. Robot states and actions in those smoke datasets are explicitly synthetic; the robot was not connected. Cancellation restored preview. The board worker passed archived 2026-11-15 images; a current check without visible board corners returned `UNKNOWN`. Current physical extrinsics and on-robot recording still require an onsite check. Existing calibration archives were not modified.
