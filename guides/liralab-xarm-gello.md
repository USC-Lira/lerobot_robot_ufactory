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

Before recording, use the camera preflight below to select views and release the preview service. The original `uf-lerobot-record` command remains available.

Recording: **Space** starts, **Right** saves, **Left** discards, **Esc** exits. Wait for saving to finish. Change `dataset.root` for a new dataset; add `-r` to append to the existing one.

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

If a requested board check returns `FAIL` or `UNKNOWN`, answer `Save this selection for RGB recording? [y/N]:` to decide once whether to proceed with unverified extrinsics. Skipping the board check deliberately selects RGB recording without verified extrinsics. Recording reuses this decision. A failed or cancelled preflight cannot silently reuse an older successful result.

To inspect devices only:

```bash
uf-camera-preflight --list
```

For unattended selection, use `--cameras=2,3,6`. Add `--check-streams` and/or `--check-board` to request checks, or `--skip-streams` and/or `--skip-board` to explicitly skip them. Without an interactive terminal, unspecified checks are skipped. `--seconds` changes the stability test duration; `--allow-unverified-calibration` accepts unverified geometry when a requested board check cannot pass.

### Recording: repeat as needed

Exit teleoperation first. Edit `dataset.root`, `dataset.repo_id` and `dataset.single_task` in `$CFG`, then run:

```bash
uf-camera-record --config_path="$CFG"
```

This reuses the saved views and reads the current robot, controller and dataset settings from `$CFG`. It does not repeat stability or board checks. It verifies that the saved cameras are still connected, pauses idle preview, launches the existing recorder and restores preview on exit. The recorder keeps its Enter/Space/arrow/Esc controls.

For a new dataset, edit `$CFG` or override its destination:

```bash
uf-camera-record --config_path="$CFG" \
  --dataset-root=~/data/my_task --repo-id=local/my_task
```

To append, keep the same destination and camera selection:

```bash
uf-camera-record --config_path="$CFG" --resume
```

If you used destination overrides, pass them again when resuming. Changing controller, views, image size or dataset FPS requires a new dataset. Repeat preflight when changing camera selection, reconnecting cameras, moving mounts or investigating a camera problem; individual episodes and dataset-name changes do not require it.

Only selected cameras are recorded at 1280×720. Including camera 2 gives a 15 fps dataset; selecting only 30 fps cameras gives 30 fps. A temporary camera assisting a single-view geometry check is never recorded. Source YAML files and calibration archives remain unchanged.

### Workstation integration

The existing `~/code/usc-camera-preview` project supplies inventory, the calibration archive and calibration environment. Both commands use its pinned, checksummed RSUSB SDK. Use the same `--preview-root`, `--calibration-python` and `--state-dir` overrides for both commands if needed. Register the commands with `uv pip install --no-deps -e .` in the existing LeRobot environment.

Preflight reports are saved under `~/.local/state/xarm-preflight/runs/`; recording configurations and reports are under `recordings/`. Reports distinguish completed, skipped, failed and cancelled checks. The preview service must be idle before a camera check or recording takes ownership of it. Its prior running/stopped state is restored after completion, cancellation or error.

Unless explicitly configured, generated recording YAML uses the validated low-latency H.264 settings. The core recorder loop is unchanged.

## Validation status

Historical setup checks tested GELLO `FT8ISRWA` joint reads and both cameras. Offline tests saved and resumed a two-camera synthetic dataset. At that time `.216` was unreachable and `.239` returned gripper communication error C19; those historical observations are not a current robot-health check.

Camera preflight validation on 2026-11-16: 71 workstation tests passed (including current GELLO and SpaceMouse regressions), plus 42 camera capture/geometry tests and the existing calibration checks. Cameras 2/3/6 passed a concurrent 30-second recording-driver stream test at approximately 14.88/29.98/29.98 fps with no read timeouts. Real camera-only LeRobot datasets for cameras 2/3 (15 fps, 30 frames/view) and 3/6 (30 fps, 60 frames/view) contained only selected views and decoded fully. Robot states and actions in those smoke datasets are explicitly synthetic; the robot was not connected. Cancellation restored preview. The board worker passed archived 2026-11-15 images; a current check without visible board corners returned `UNKNOWN`. Current physical extrinsics and on-robot recording still require an onsite check. Existing calibration archives were not modified.
