# Right xArm7 with a SpaceMouse

The SpaceMouse is covered in the main [LIRA Lab xArm7 Guide](liralab-xarm-gello.md). Follow it with this profile:

```bash
CFG=config/liralab/xarm7_216_spacemouse.yaml
```

The two SpaceMouse-specific points:

- **Workstation, once (administrator, already done):** `sudo apt-get install -y spacenavd libspnav-dev` and `sudo systemctl enable --now spacenavd`.
- **Controls:** push or twist to move along the fixed robot-base axes, and let go to stop. Hold the left button to open the gripper and the right button to close it. Speed limits are 50 mm/s and 15°/s.
