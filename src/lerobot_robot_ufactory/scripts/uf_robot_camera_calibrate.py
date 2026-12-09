"""Measure where an xArm's base sits relative to the bench camera rig.

This program never moves the arm: it only reads the pose the arm reports. Mount the
ChArUco board of the camera calibration rigidly on the tool, then move the arm with
GELLO teleoperation in another terminal (without touching the GELLO trigger) or with
xArm Studio, holding it still at each pose while a sample is taken.

    uf-robot-camera-calibrate --config_path config/liralab/xarm7_216_gello.yaml --cameras 2,3,6

The result is installed as the file the setup names (robot_camera_calibration), so
every later recording stores the robot-to-camera transform.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from lerobot_robot_ufactory.calibration.robot_camera import (
    DEFAULT_LIMITS, MIN_CORNERS, BoardDetector, View, calibrate, camera_model, ideal_pixels, matrix_to_rotvec,
    xarm_pose_to_matrix,
)
from lerobot_robot_ufactory.episode_format.common import utc_string

STILL_TRANSLATION_MM = 0.3
STILL_ROTATION_RAD = np.radians(0.1)
STILL_PIXELS = 0.7
FRAME_WAIT_S = 2.0


class SampleRejected(Exception):
    pass


class ReadOnlyArm:
    """Reads the arm's reported pose and controller offsets. It has no way to command motion."""

    def __init__(self, address, factory=None):
        self.address, self.factory, self.api = address, factory, None

    def __enter__(self):
        if self.factory is None:
            from xarm.wrapper import XArmAPI as factory
        else:
            factory = self.factory
        self.api = factory(self.address, is_radian=True)
        if not getattr(self.api, "connected", False):
            raise ConnectionError(f"Could not connect to the xArm at {self.address}.")
        deadline = time.monotonic() + 3
        reporter = getattr(self.api, "_arm", None)
        while not (getattr(reporter, "reported", False) and not getattr(reporter, "_is_first_report", True)):
            if time.monotonic() > deadline:
                raise ConnectionError("The xArm did not report its state within 3 seconds.")
            time.sleep(.05)
        return self

    def __exit__(self, *_):
        if self.api is not None:
            self.api.disconnect()

    def pose(self):
        code, pose = self.api.get_position_aa(is_radian=True)
        if code != 0 or pose is None or len(pose) < 6 or not np.isfinite(pose[:6]).all():
            raise ConnectionError(f"The xArm pose is unavailable (SDK code {code}).")
        return [float(value) for value in pose[:6]]

    def controller(self):
        from lerobot_robot_ufactory.scripts._uf_lerobot.episode import controller_calibration

        offsets = controller_calibration(self.api)
        return {"world_offset": offsets["world_offset"], "tcp_offset": offsets["tcp_offset"],
                "serial": str(getattr(self.api, "sn", "") or ""),
                "firmware": list(getattr(self.api, "version_number", []) or [])}


def pose_change(first, second):
    a, b = xarm_pose_to_matrix(first), xarm_pose_to_matrix(second)
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
            float(np.linalg.norm(matrix_to_rotvec(a[:3, :3].T @ b[:3, :3]))))


def fresh_frames(session, serials, after):
    """One frame per camera, captured after the given monotonic time."""
    deadline = time.monotonic() + FRAME_WAIT_S
    images = {}
    while len(images) < len(serials):
        for serial in serials:
            shot = session.snapshot(serial)
            if shot is not None and shot[1] > after:
                images[serial] = shot[0]
        if time.monotonic() > deadline:
            missing = sorted(set(serials) - set(images))
            raise SampleRejected(f"No fresh frame from camera(s) {', '.join(missing)}.")
        time.sleep(.01)
    return images


def capture_sample(session, arm, serials, detector, index, folder, clock=time.monotonic):
    """Read the pose, take frames twice, and keep the sample only if nothing moved."""
    first = arm.pose()
    early = fresh_frames(session, serials, clock() + .05)
    time.sleep(.25)
    late = fresh_frames(session, serials, clock())
    second = arm.pose()
    moved_mm, moved_rad = pose_change(first, second)
    if moved_mm > STILL_TRANSLATION_MM or moved_rad > STILL_ROTATION_RAD:
        raise SampleRejected(f"The arm moved during the sample ({moved_mm:.2f} mm). Hold it still and retry.")
    detections, counts = {}, {}
    for serial in serials:
        ids, pixels = detector.detect(late[serial])
        ids_before, pixels_before = detector.detect(early[serial])
        common, here, there = np.intersect1d(ids, ids_before, return_indices=True)
        if len(common) and np.median(np.linalg.norm(pixels[here] - pixels_before[there], axis=1)) > STILL_PIXELS:
            raise SampleRejected(f"The board moved in camera {serial}. Hold it still and retry.")
        counts[serial] = len(ids)
        if len(ids) >= MIN_CORNERS:
            detections[serial] = {"ids": ids.tolist(), "pixels": pixels.tolist()}
            save_image(folder / f"sample-{index:02d}-{serial}.png", late[serial])
    if not detections:
        raise SampleRejected(f"No camera saw {MIN_CORNERS} or more board corners "
                             f"({', '.join(f'{s}: {n}' for s, n in counts.items())}).")
    return {"index": index, "time_utc": utc_string(datetime.now(timezone.utc)),
            "pose_mm_axis_angle_rad": second, "pose_before": first, "detections": detections}


def save_image(path, image_rgb):
    import cv2

    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def solve_samples(samples, archive, board_spec, limits=None):
    corners = BoardDetector(board_spec).corners
    serials = sorted({serial for sample in samples for serial in sample["detections"]})
    cameras = {serial: camera_model(archive["cameras"][serial]) for serial in serials}
    poses, views = [], []
    for index, sample in enumerate(samples):
        poses.append(xarm_pose_to_matrix(sample["pose_mm_axis_angle_rad"]))
        for serial, found in sample["detections"].items():
            ids = np.asarray(found["ids"], dtype=np.int64)
            pixels = ideal_pixels(found["pixels"], cameras[serial]["intrinsics"])
            views.append(View(index, serial, corners[ids], pixels))
    return calibrate(poses, views, cameras, limits)


def calibration_document(result, *, robot, camera_calibration_id, archive, board_spec, controller, evidence):
    created = datetime.now(timezone.utc)
    return {
        "schema_version": 1, "kind": "robot_camera_calibration",
        "calibration_id": f"{robot['arm_id']}-robot-camera-{created:%Y%m%dT%H%M%SZ}",
        "created_utc": utc_string(created), "status": result["status"],
        "arm": {"arm_id": robot["arm_id"], "robot_ip": str(robot["robot_ip"])},
        "camera_calibration_id": camera_calibration_id,
        "camera_reference_serial": archive["reference_serial"],
        "convention": ("p_robot_base = T_robot_base_from_camera_reference @ p_camera_reference; metres; "
                       "the camera reference is the archive's reference camera optical frame "
                       "(x right, y down, z forward); robot base is the frame the controller reports poses in"),
        "T_robot_base_from_camera_reference": result["T_robot_base_from_camera_reference"].tolist(),
        "T_tcp_from_board": result["T_tcp_from_board"].tolist(),
        "controller_world_offset": controller["world_offset"], "controller_tcp_offset": controller["tcp_offset"],
        "arm_serial": controller["serial"], "controller_firmware": controller["firmware"],
        "board": {key: board_spec.get(key) for key in ("name", "physical_board_id", "dictionary", "squares_x",
                                                         "squares_y", "square_length_m", "marker_length_m")},
        "samples": result["samples"], "views": result["views"],
        "residuals": result["residuals"], "pose_diversity": result["pose_diversity"],
        "checks": result["checks"], "limits": result["limits"],
        "method": ("closed-form initialization (Park-Martin rotation, linear translation), then "
                   "reprojection-error refinement over all corners; leave-one-sample-out accuracy"),
        "evidence": evidence,
    }


def print_result(result):
    residuals = result["residuals"]
    fit, held_out = residuals["reprojection"], residuals["leave_one_sample_out"]
    print(f"\nSamples: {result['samples']} ({result['views']} camera views)")
    print(f"Reprojection error: RMS {fit['rms_px']:.2f} px, 95% {fit['p95_px']:.2f} px")
    print(f"Held-out samples:   RMS {held_out['rms_px']:.2f} px, 95% {held_out['p95_px']:.2f} px")
    for serial, row in residuals["per_camera"].items():
        print(f"  camera {serial}: RMS {row['rms_px']:.2f} px over {row['corners']} corners")
    diversity = result["pose_diversity"]
    print(f"Tool rotation range {diversity['rotation_range_deg']:.0f} deg, axis spread "
          f"{diversity['rotation_axis_spread']:.2f}")
    board_offset = np.linalg.norm(result["T_tcp_from_board"][:3, 3])
    print(f"Board centre-of-frame offset from the TCP: {board_offset * 1000:.0f} mm")
    for name, passed in result["checks"].items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name.replace('_', ' ')}")
    print(f"Result: {result['status']}")


def collect(args, setup, robot, archive, board_spec, folder):
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    from lerobot_robot_ufactory.utils.camera_preflight import CameraSession, preview_handoff, select_cameras

    devices = cli.inventory(args)
    names = {str(camera["serial"]) for camera in setup["cameras"].values()}
    if args.cameras:
        chosen = select_cameras(args.cameras, devices)
    else:
        chosen = select_cameras(",".join(str(d["number"]) for d in devices if d["connected"]
                                         and d["serial"] in names and d["serial"] in archive["cameras"]), devices)
    for camera in chosen:
        if camera["serial"] not in names or camera["serial"] not in archive["cameras"] or camera["backend"] != "realsense":
            raise ValueError(f"Camera {camera['number']} is not a calibrated camera of setup {setup['setup_id']}.")
    serials = [camera["serial"] for camera in chosen]
    detector = BoardDetector(board_spec)
    samples = []
    print(f"\nCalibrating {robot['arm_id']} ({robot['robot_ip']}) with cameras "
          f"{', '.join(str(c['number']) for c in chosen)}. This program never moves the arm.")
    print("Mount the board rigidly on the tool. Move the arm with GELLO (do not press the trigger) or "
          "xArm Studio. Vary the tilt by about 30 degrees around several axes and cover the task area. "
          f"Take {args.min_samples}-20 samples.")
    with cli.operation_lock(args.state_dir.expanduser().resolve()), preview_handoff(), \
            CameraSession(chosen) as session, ReadOnlyArm(str(robot["robot_ip"])) as arm:
        controller = arm.controller()
        if "status" in controller["world_offset"]:
            raise ConnectionError("The controller did not report its world offset; it is needed to tell "
                                  "whether the calibration still applies later.")
        while True:
            command = input(f"[{len(samples)} samples] Enter = take sample, u = undo, q = finish, x = cancel: ")
            command = command.strip().lower()
            if command == "":
                try:
                    sample = capture_sample(session, arm, serials, detector, len(samples), folder)
                except SampleRejected as exc:
                    print(f"Not taken: {exc}")
                    continue
                samples.append(sample)
                (folder / "samples.json").write_text(json.dumps({"samples": samples}, indent=1))
                seen = ", ".join(f"{s} ({len(d['ids'])} corners)" for s, d in sample["detections"].items())
                print(f"Sample {len(samples)}: {seen}")
            elif command == "u" and samples:
                removed = samples.pop()
                for path in folder.glob(f"sample-{removed['index']:02d}-*.png"):
                    path.unlink()
                (folder / "samples.json").write_text(json.dumps({"samples": samples}, indent=1))
            elif command == "q":
                if len(samples) >= args.min_samples or (
                        len(samples) >= 3 and input("Too few samples to pass. Solve anyway? [y/N]: ")
                        .strip().lower() in ("y", "yes")):
                    return samples, controller
            elif command == "x":
                raise KeyboardInterrupt


def run(args):
    import yaml

    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    from lerobot_robot_ufactory.scripts._uf_lerobot.setup_config import load_setups, match_setup, setups_folder

    profile = yaml.safe_load(args.config_path.expanduser().resolve().read_text())
    setup = match_setup(profile["robot"], load_setups(setups_folder(args.config_path)))
    robots = {robot["arm_id"]: robot for robot in setup["robots"].values()}
    if args.arm is None and len(robots) > 1:
        raise ValueError(f"This profile drives several arms; choose one with --arm ({', '.join(robots)}).")
    robot = robots.get(args.arm) if args.arm else next(iter(robots.values()))
    if robot is None:
        raise ValueError(f"--arm must be one of {', '.join(robots)}.")
    target = robot.get("robot_camera_calibration")
    if args.solve_only:
        folder = args.solve_only.expanduser().resolve()
        saved = json.loads((folder / "run.json").read_text())
        samples, controller = json.loads((folder / "samples.json").read_text())["samples"], saved["controller"]
        camera_calibration_id, archive, board_spec = saved["camera_calibration_id"], saved["archive"], saved["board"]
    else:
        cli.configure_sdk(args)
        camera_calibration_id, archive = cli.run_worker(args, "--episode-calibration-worker")
        board_spec = json.loads(args.board.read_text()) if args.board else archive["board"]
        folder = cli.make_run_folder(args.state_dir.expanduser().resolve(), "robot-camera")
        samples, controller = collect(args, setup, robot, archive, board_spec, folder)
        (folder / "run.json").write_text(json.dumps({
            "camera_calibration_id": camera_calibration_id, "archive": archive, "board": board_spec,
            "controller": controller, "setup_id": setup["setup_id"], "arm": robot["arm_id"]}, indent=1))
    result = solve_samples(samples, archive, board_spec, {"min_samples": args.min_samples})
    document = calibration_document(result, robot=robot, camera_calibration_id=camera_calibration_id,
                                    archive=archive, board_spec=board_spec, controller=controller,
                                    evidence=str(folder))
    (folder / "result.json").write_text(json.dumps(document, indent=2))
    print_result(result)
    print(f"Report and images: {folder}")
    if result["status"] != "PASS":
        print("Not installed. Take more varied samples (or check the board mount) and run again.")
        return 1
    if not target:
        print("The setup names no robot_camera_calibration file for this arm; copy result.json there by hand.")
        return 0
    path = (Path(setup["path"]).parent / target).resolve()
    if args.yes or (sys.stdin.isatty() and input(f"Install as {path}? [y/N]: ").strip().lower() in ("y", "yes")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"Installed {path}. Commit it so other accounts get it; recordings now include the "
              "robot-to-camera transform.")
    return 0


def parse_args(argv=None):
    from lerobot_robot_ufactory.scripts.uf_camera_preflight import DEFAULT_PREVIEW_ROOT

    parser = argparse.ArgumentParser(description="Measure an xArm's base relative to the camera rig "
                                                 "(read-only: never moves the arm).")
    parser.add_argument("--config_path", type=Path, required=True, help="The arm's recording profile")
    parser.add_argument("--arm", help="Arm ID to calibrate, for a two-arm profile")
    parser.add_argument("--cameras", help="Comma-separated camera numbers (default: all calibrated setup cameras)")
    parser.add_argument("--board", type=Path, help="Board JSON (default: the camera calibration's board)")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_LIMITS["min_samples"])
    parser.add_argument("--solve-only", type=Path, help="Solve again from a previous run folder")
    parser.add_argument("--yes", action="store_true", help="Install a passing result without asking")
    parser.add_argument("--preview-root", type=Path, default=DEFAULT_PREVIEW_ROOT)
    parser.add_argument("--calibration-python", type=Path)
    parser.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/xarm-preflight")
    args = parser.parse_args(argv)
    args.preview_root = args.preview_root.expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Cancelled. Nothing was installed.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
