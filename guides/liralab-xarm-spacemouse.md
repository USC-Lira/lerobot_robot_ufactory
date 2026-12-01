# Right xArm7 with SpaceMouse Compact

Use the right arm (`192.168.1.216`) with the original UFACTORY gripper. Shared account setup and camera checks are in [xArm Setup](https://app.notion.com/p/407017f4566081cbaa38e2a6ced8cb8b).

## 1. One-time setup

**Once per workstation — administrator.** Already done on this lab workstation; skip this step here.

```bash
sudo apt-get install -y spacenavd libspnav-dev
sudo systemctl enable --now spacenavd
```

**Once per account.** Use the account and environment from the main xArm Setup page, then add SpaceMouse support. Already done for `peiqi`.

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
uv pip install --torch-backend cpu -e ".[spacemouse]"
```

## 2. Every session

Turn on the right arm, connect one SpaceMouse by USB, and clear the workspace. Keep the emergency stop accessible.

Open a workstation desktop terminal and run:

```bash
cd ~/code/lerobot_robot_ufactory
source .venv/bin/activate
CFG=config/liralab/xarm7_216_spacemouse.yaml
```

Keep using this terminal. Repeat these three lines only when opening a new terminal.

### Teleoperate

```bash
uf-robot-teleop --config_path="$CFG"
```

- Release the controller, then press **Enter** to initialize the arm and open the gripper.
- **Space** starts/pauses; **Esc** exits.
- Push or twist to move the arm; release to stop. Directions follow the fixed robot-base axes.
- Hold **left button** to open the gripper; hold **right button** to close. Release to hold its opening.

### Record, when needed

Exit teleoperation first. For first-time camera selection and the shared collection root, follow the [recording instructions](liralab-xarm-gello.md#recording-repeat-as-needed). Then run:

```bash
uf-camera-record --config_path="$CFG"
```

Choose your user and task. **Space** starts, **Right** ends the trial early, **Left** ends it with a default of discard, and **Esc** exits. Select the outcome and whether to keep the trial. The profile defaults to one episode of up to 15 seconds.

*Tested onsite: SpaceMouse teleoperation. On-robot recording still needs validation.*
