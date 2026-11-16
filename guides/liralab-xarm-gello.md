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

## Camera preflight and video selection

On the configured USC workstation, activate the existing LeRobot environment and choose the arm profile:

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
CFG=config/liralab/xarm7_216_gello.yaml
uf-camera-preflight --config_path="$CFG"
```

Select camera numbers, for example `2,3,6`. The next run remembers the selection. The tool lists physical presence separately from preview status, temporarily pauses idle camera preview, and tests all selected streams together for 30 seconds using the recording driver. A desktop terminal shows a small preview; SSH works without a preview window. Hold the existing 25 mm ChArUco board (ID35–69) still in the shared view when prompted. The board can be removed after the check.

To inspect devices without pausing preview:

```bash
uf-camera-preflight --list
```

To check and then launch normal xArm recording with selected videos:

```bash
uf-camera-preflight --config_path="$CFG" --record
```

The recorder keeps its normal Enter/Space/arrow/Esc controls. Camera checks do not connect to the robot or GELLO; `--record` starts the normal hardware initialization after checks. Exit teleoperation before recording.

- `PASS`: the check passed.
- `WARN`: reduced streaming performance or unverified extrinsics; inspect the reported reason.
- `FAIL` for a stream: recording is blocked until the camera fault is resolved.
- `FAIL` for extrinsics: the saved relative poses failed the board check; inspect the setup and recalibrate if needed.
- `UNKNOWN` for extrinsics: no conclusion, for example the board is hidden or a view has no saved extrinsics. This is not a successful calibration check.

When extrinsics are `FAIL` or `UNKNOWN`, the tool asks `Continue with RGB recording? [y/N]:`. Continuing saves that decision in the report and does not mark geometry as verified. Non-interactive recording requires explicit `--allow-unverified-calibration` in this situation. `--skip-board` deliberately produces `UNKNOWN`.

Reports, board evidence and the generated `record.yaml` are saved under `~/.local/state/xarm-preflight/runs/`. The output prints the exact paths. The generated configuration only contains selected cameras. Camera 2 is the 15 fps D415, so including it sets the dataset to 15 fps; selecting only 30 fps cameras sets it to 30 fps. Source cameras keep their validated native rates. Existing `front` and `overhead` names are preserved; other default names are `side`, `near_side`, `closeup` and `rear`. A temporary witness used to check a single view is never recorded. Unless an encoder is explicitly configured, preflight selects low-latency H.264 (`ultrafast`, CRF 23, two encoder threads); the default AV1 encoder stalled camera readers during the live write test.

Choose a new dataset or explicitly resume a compatible one:

```bash
uf-camera-preflight --config_path="$CFG" --cameras=2,3,6 --record \
  --dataset-root=~/data/my_task --repo-id=local/my_task
uf-camera-preflight --config_path="$CFG" --cameras=2,3,6 --record --resume
```

For resume, `dataset.root` in the source profile must point to that dataset, or pass the same `--dataset-root` and `--repo-id` again. Changing views, resolution or dataset FPS requires a new dataset. The original robot, GELLO and task settings are retained.

The existing `~/code/usc-camera-preview` project supplies the camera inventory, checksummed calibration archive and calibration environment. Preflight uses its pinned, checksummed RSUSB build for both checking and the recorder it launches; the workstation's default V4L2 SDK cannot enumerate this setup reliably. The board worker runs in the existing calibration environment, so SciPy is not added to the LeRobot environment. Use `--preview-root` or `--calibration-python` if these locations differ. Install this checkout with `uv pip install --no-deps -e .` after activating the existing environment to register the new command.

The existing preview service must be idle before handoff. Its previous running/stopped state and disabled-camera settings are preserved on completion, cancellation or error. Preflight verifies relative camera geometry only, not camera-to-robot hand-eye calibration or dynamic synchronization. A 30-second stream check does not guarantee indefinite recording performance.

## Validation status

Historical setup checks tested GELLO `FT8ISRWA` joint reads and both cameras. Offline tests saved and resumed a two-camera synthetic dataset. At that time `.216` was unreachable and `.239` returned gripper communication error C19; those historical observations are not a current robot-health check.

Camera preflight validation on 2026-11-16: 71 workstation tests passed (including current GELLO and SpaceMouse regressions), plus 42 camera capture/geometry tests and the existing calibration checks. Cameras 2/3/6 passed a concurrent 30-second recording-driver stream test at approximately 14.88/29.98/29.98 fps with no read timeouts. Real camera-only LeRobot datasets for cameras 2/3 (15 fps, 30 frames/view) and 3/6 (30 fps, 60 frames/view) contained only selected views and decoded fully. Robot states and actions in those smoke datasets are explicitly synthetic; the robot was not connected. Cancellation restored preview. The board worker passed archived 2026-11-15 images; a current check without visible board corners returned `UNKNOWN`. Current physical extrinsics and on-robot recording still require an onsite check. Existing calibration archives were not modified.
