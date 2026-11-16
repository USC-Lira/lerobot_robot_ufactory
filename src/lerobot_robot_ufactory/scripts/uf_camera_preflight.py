"""English camera preflight CLI; the recorder and calibration archives stay unchanged."""

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


DEFAULT_PREVIEW_ROOT = Path.home()/"code/usc-camera-preview"


def configure_sdk(args):
    """Use the deployed, checksummed SDK for both this process and its recorder."""
    import hashlib
    manifest_path = args.preview_root/"analysis_deps/rsusb-2.58.2/build_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    native = (manifest_path.parent/manifest["native_module"]).resolve()
    if not native.is_relative_to(manifest_path.parent.resolve()) or not native.is_file():
        raise RuntimeError("The pinned camera SDK is missing or has an invalid path.")
    if (native.stat().st_size != manifest["native_module_bytes"] or
            hashlib.sha256(native.read_bytes()).hexdigest() != manifest["native_module_sha256"]):
        raise RuntimeError("The pinned camera SDK checksum does not match its manifest.")
    if manifest["backend"] != "RSUSB" or manifest["python_version"].split(".")[:2] != [str(sys.version_info.major), str(sys.version_info.minor)]:
        raise RuntimeError("The pinned RSUSB SDK is incompatible with this Python environment.")
    path = str(manifest_path.parent/"python")
    sys.path.insert(0, path)
    os.environ["PYTHONPATH"] = path+os.pathsep+os.environ.get("PYTHONPATH", "")
    os.environ["USC_RSUSB_MANIFEST"] = str(manifest_path)
    import pyrealsense2 as rs
    import pyrealsense2.pyrealsense2 as loaded
    if Path(loaded.__file__).resolve() != native or rs.__version__ != manifest["sdk_version"]:
        raise RuntimeError("A different RealSense SDK was already loaded. Start a fresh preflight process.")
    return {"version": manifest["sdk_version"], "backend": "RSUSB", "manifest": str(manifest_path),
            "native_module_sha256": manifest["native_module_sha256"]}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def calibration_archive(root):
    registry = json.loads((root/"calibrations/registry.json").read_text())
    active = next(c for c in registry["calibrations"] if c["id"] == registry["active_calibration"])
    folder = (root/"calibrations"/active["path"]).resolve()
    # Reuse the existing independent archive verifier without its console output.
    import contextlib
    import io
    from tools.verify_calibration import verify
    with contextlib.redirect_stdout(io.StringIO()):
        verify(folder)
    return active["id"], json.loads((folder/"extrinsics.json").read_text())


def worker(args):
    """Runs in the existing calibration environment, not the LeRobot environment."""
    root = args.preview_root.expanduser().resolve()
    sys.path.insert(0, str(root))
    if args.inventory_worker:
        from preview import CAMERAS
        factories = json.loads((root/"factory_intrinsics_1280x720.json").read_text())["cameras"]
        print(json.dumps([{**c, "fps": factories[c["serial"]]["fps"]} for c in CAMERAS]))
        return 0
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from capture_system.common import CaptureError
    from capture_system.preflight import BoardVerifier
    request = json.loads(args.board_worker.read_text())
    try:
        calibration_id, extrinsics = calibration_archive(root)
        serials = list(request["factories"])
        missing = sorted(set(request["selected_serials"])-set(extrinsics["cameras"]))
        if missing or len(serials) < 2:
            raise CaptureError("board_coverage", "At least two calibrated views are required; selected views without extrinsics: "+", ".join(missing))
        if set(serials)-set(extrinsics["cameras"]):
            raise CaptureError("board_coverage", "A check camera has no archived extrinsics.")
        extrinsics = copy.deepcopy(extrinsics)
        extrinsics["cameras"] = {s: extrinsics["cameras"][s] for s in serials}
        changes = []
        for serial in serials:
            old = extrinsics["cameras"][serial]["factory_intrinsics"]
            factory = request["factories"][serial]
            keys = ("fx", "fy", "cx", "cy", "coeffs", "distortion_model", "image_size")
            if any(old.get(k) != factory.get(k) for k in keys):
                changes.append(serial)
            extrinsics["cameras"][serial]["factory_intrinsics"] = factory
        verifier = BoardVerifier({"extrinsics": extrinsics})
        samples, previous = [], None
        for index, group in enumerate(request["groups"]):
            rows = []
            for serial in serials:
                entry = group[serial]
                image = cv2.imread(str(args.board_worker.parent/entry["file"]))
                if image is None:
                    raise CaptureError("board_not_visible", "A board snapshot could not be read.")
                rows.append(verifier.detect(SimpleNamespace(serial=serial, image=image,
                    time_ns=int(entry["time_s"]*1e9), epoch="preflight", sequence=index)))
            current = {(row["serial"], m["id"]): np.asarray(m["raw"][0])
                       for row in rows for m in row["markers"]}
            if previous is not None:
                common = set(current)&set(previous)
                covered = {serial for serial, _ in common}
                if covered != set(serials) or np.quantile(
                        [np.linalg.norm(current[k]-previous[k]) for k in common], .95) > 2.:
                    raise CaptureError("board_moving", "The board moved. Hold it still and repeat the check.")
            samples.append(verifier.verify(rows))
            previous = current
        if len(samples) < 3:
            raise CaptureError("board_coverage", "Three stationary board samples are required.")
        result = {"status": "PASS", "calibration_id": calibration_id, "samples": samples,
                  "factory_changes_from_archive": changes, "camera_parameters_refitted": False,
                  "scope": "relative camera extrinsics only; no robot hand-eye or dynamic timing validation"}
    except CaptureError as exc:
        result = {"status": "FAIL" if exc.code in ("extrinsics_invalid", "board_cheirality") else "UNKNOWN",
                  "code": exc.code, "message": str(exc), "camera_parameters_refitted": False}
    print(json.dumps(result, allow_nan=False))
    return 0


def run_worker(args, *worker_args):
    python = args.calibration_python or args.preview_root/".venv-recording/bin/python"
    if not Path(python).is_file():
        raise ValueError("Calibration Python was not found. Set --preview-root or --calibration-python to the existing camera project.")
    try:
        result = subprocess.run([str(python), str(Path(__file__).resolve()),
            "--preview-root", str(args.preview_root), *map(str, worker_args)],
            text=True, capture_output=True, check=True, timeout=90)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip().splitlines()
        raise RuntimeError("Calibration helper failed: "+(detail[-1] if detail else str(exc))) from exc
    return json.loads(result.stdout)


def inventory(args):
    from lerobot_robot_ufactory.utils.camera_preflight import ROLES, find_v4l_rgb
    import pyrealsense2 as rs
    entries = run_worker(args, "--inventory-worker")
    devices = {d.get_info(rs.camera_info.serial_number): d.get_info(rs.camera_info.name)
               for d in rs.context().query_devices()}
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:8765/api/status", timeout=3) as response:
            states = {c["serial"]: c for c in json.load(response)["cameras"]}
    except OSError:
        states = {}
    known = {c["serial"] for c in entries}
    entries += [{"serial": s, "model": model, "backend": "realsense", "fps": 30}
                for s, model in sorted(devices.items()) if s not in known]
    result = []
    for number, entry in enumerate(entries, 1):
        serial = entry["serial"]
        paths = sorted(p for p in Path("/dev/v4l/by-id").glob("*video-index*")
                       if serial.lower() in p.name.lower())
        state = states.get(serial, {})
        preview = ("ACTIVE" if state.get("live") else "DISABLED" if "停用" in (state.get("error") or "")
                   else "ERROR" if state.get("error") else "OFFLINE")
        key = ROLES[number-1] if number <= len(ROLES) else "camera_"+serial
        result.append({"number": number, "serial": serial, "key": key, "model": entry["model"],
            "backend": entry["backend"], "fps": entry["fps"],
            "device_path": find_v4l_rgb(paths) if entry['backend'] != 'realsense' else (str(paths[0]) if paths else None),
            "connected": serial in devices or bool(paths), "preview": preview})
    return result


def board_check(args, session, selected, folder):
    import cv2
    if args.skip_board:
        return {"status": "UNKNOWN", "message": "Board verification was skipped."}
    print("Place the ChArUco board in the shared view and hold it still.", flush=True)
    if sys.stdin.isatty():
        input("Press Enter when the board is stationary: ")
    groups = []
    for index in range(3):
        time.sleep(.8)
        group = {}
        for spec in session.specs:
            shot = session.snapshot(spec["serial"])
            if shot is None or time.monotonic()-shot[1] > .5:
                return {"status": "UNKNOWN", "message": "A check camera has no fresh board frame."}
            filename = f"board-{index}-{spec['serial']}.png"
            if not cv2.imwrite(str(folder/filename), cv2.cvtColor(shot[0], cv2.COLOR_RGB2BGR)):
                raise RuntimeError("Could not save a board snapshot.")
            group[spec["serial"]] = {"file": filename, "time_s": shot[1]}
        groups.append(group)
    request = {"factories": session.factories(), "selected_serials": [c["serial"] for c in selected],
               "groups": groups}
    path = folder/"board-request.json"
    write_json(path, request)
    try:
        return run_worker(args, "--board-worker", path)
    except (subprocess.SubprocessError, ValueError, RuntimeError) as exc:
        return {"status": "UNKNOWN", "message": "Calibration checker failed: "+str(exc)}


def record(config_path, resume):
    command = [str(Path(sys.executable).with_name("uf-lerobot-record")), "--config_path="+str(config_path)]
    if resume:
        command.append("-r")
    process = subprocess.Popen(command)
    stopping = None
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    def stop(signum, _):
        nonlocal stopping
        if stopping is not None:
            return
        stopping = time.monotonic()
        print("Stopping the recorder and waiting for dataset finalization...", flush=True)
        # Terminal Ctrl+C already reaches both parent and child. Sending it a
        # second time could interrupt the child's dataset-finalization handler.
        if signum == signal.SIGTERM:
            process.send_signal(signal.SIGINT)
    for sig in previous:
        signal.signal(sig, stop)
    try:
        while True:
            try:
                code = process.wait(timeout=.5)
                if stopping is not None:
                    raise KeyboardInterrupt
                return code
            except subprocess.TimeoutExpired:
                if stopping is not None and time.monotonic()-stopping > 60:
                    process.terminate()
                    process.wait(timeout=30)
                    raise KeyboardInterrupt
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run(args):
    import fcntl
    import yaml
    from lerobot_robot_ufactory.utils.camera_preflight import (
        CameraSession, check_dataset, preview_handoff, select_cameras, session_config,
    )
    sdk = configure_sdk(args)
    devices = inventory(args)
    print("Camera inventory (physical presence and preview status are independent):")
    for c in devices:
        presence = "CONNECTED" if c["connected"] else "NOT DETECTED"
        print(f"  {c['number']}: {c['key']:<10} {c['model']:<8} {c['serial']} | {presence} | preview {c['preview']}")
    if args.list:
        return 0
    if args.config_path is None:
        raise ValueError("--config_path is required for a preflight check.")
    source = args.config_path.expanduser().resolve()
    original = yaml.safe_load(source.read_text())
    state = args.state_dir.expanduser()
    state.mkdir(parents=True, exist_ok=True)
    with (state/"operation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another xArm camera preflight or recording is already running.") from None
        saved = state/"selection.json"
        default = ",".join(str(c["number"]) for c in devices if c["number"] in (2, 3, 6) and c["connected"])
        if saved.exists():
            previous = json.loads(saved.read_text())["serials"]
            restored = [c for c in devices if c["serial"] in previous and c["connected"]]
            if len(restored) == len(previous):
                default = ",".join(str(c["number"]) for c in restored)
        selection = args.cameras
        if selection is None:
            if not sys.stdin.isatty():
                raise ValueError("Non-interactive checks require --cameras, for example --cameras 2,3,6.")
            selection = input(f"Select cameras [{default}]: ").strip() or default
        chosen = select_cameras(selection, devices)
        config, features = session_config(original, chosen)
        if args.dataset_root:
            config["dataset"]["root"] = str(args.dataset_root.expanduser().resolve())
        if args.repo_id:
            config["dataset"]["repo_id"] = args.repo_id
        if args.record:
            check_dataset(config, features, args.resume)
        folder = state/"runs"/(time.strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])
        folder.mkdir(parents=True)
        config_path, report_path = folder/"record.yaml", folder/"report.json"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        report = {"schema_version": 1, "status": "RUNNING", "source_config": str(source),
                  "recording_config": str(config_path), "selected_cameras": chosen,
                  "dataset_fps": config["dataset"]["fps"], "started_unix": time.time(),
                  "recorder_started": False}
        report["camera_sdk"] = sdk
        write_json(report_path, report)
        try:
            # A single selected view may use a temporary calibrated witness; it is not recorded.
            check_specs = list(chosen)
            if len(chosen) == 1 and not args.skip_board:
                witnesses = [c for c in devices if c["connected"] and c["number"] in (1, 2, 3, 6)
                             and c["serial"] != chosen[0]["serial"]]
                if witnesses:
                    witness = min(witnesses, key=lambda c: (c["preview"] != "ACTIVE", c["number"]))
                    check_specs.append(witness)
                    print(f"Camera {witness['number']} will assist the extrinsics check only; it will not be recorded.")
            with preview_handoff():
                with CameraSession(check_specs, required_serials={c['serial'] for c in chosen}) as session:
                    print(f"Testing selected cameras for {args.seconds:g} seconds...", flush=True)
                    measured = session.measure(args.seconds, not args.no_preview)
                    selected_serials = {c["serial"] for c in chosen}
                    report["streams"] = {s: v for s, v in measured.items() if s in selected_serials}
                    report["check_streams"] = measured
                    report["auxiliary_camera_errors"] = {s: e for s, e in session.errors.items() if s not in selected_serials}
                    for c in chosen:
                        m = measured[c["serial"]]
                        print(f"{m['status']}: Camera {c['number']}: {m['effective_fps']:.2f}/{m['target_fps']} fps, "
                              f"{m['timeouts']} timeouts, longest gap {m['max_no_new_frame_ms']:.1f} ms")
                    if any(v['status'] == 'FAIL' for v in report['streams'].values()):
                        report['extrinsics'] = {'status': 'UNKNOWN', 'message': 'Resolve the camera stream fault before checking the board.'}
                    else:
                        report["extrinsics"] = board_check(args, session, chosen, folder)
                stream_status = [v["status"] for v in report["streams"].values()]
                report["status"] = "FAIL" if "FAIL" in stream_status else "WARN" if (
                    "WARN" in stream_status or report["extrinsics"]["status"] != "PASS") else "PASS"
                ext = report["extrinsics"]
                print(f"{ext['status']}: Extrinsics. "+ext.get("message", "Stationary-board checks passed."))
                print(f"Recording configuration: {config_path}\nReport: {report_path}")
                write_json(saved, {"serials": [c["serial"] for c in chosen]})
                write_json(report_path, report)
                if args.record and report["status"] != "FAIL":
                    consent = ext["status"] == "PASS" or args.allow_unverified_calibration
                    if not consent and sys.stdin.isatty():
                        consent = input("Extrinsics are not verified. Continue with RGB recording? [y/N]: ").strip().lower() in ("y", "yes")
                    report["unverified_calibration_accepted"] = ext["status"] != "PASS" and consent
                    if consent:
                        # Cameras are closed here; preview stays paused until the recorder exits.
                        report["recorder_started"] = True
                        write_json(report_path, report)
                        report["recorder_exit_code"] = record(config_path, args.resume)
                        return report["recorder_exit_code"]
                    print("Recording was not started. Use a visible stationary board or explicitly accept unverified extrinsics.")
                elif not args.record:
                    print("To check again and record, rerun this command with --record.")
                return 2 if report["status"] == "FAIL" else 1 if report["status"] == "WARN" else 0
        except KeyboardInterrupt:
            report["status"] = "CANCELLED"
            raise
        except Exception as exc:
            report.update(status="FAIL", error=str(exc))
            raise
        finally:
            report["finished_unix"] = time.time()
            write_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description="Check camera connectivity, streaming stability and saved extrinsics before xArm recording.")
    parser.add_argument("--config_path", type=Path, help="Existing xArm recording YAML; never overwritten")
    parser.add_argument("--cameras", help="Comma-separated camera numbers; omit for interactive selection")
    parser.add_argument("--list", action="store_true", help="List physical cameras without pausing preview")
    parser.add_argument("--seconds", type=float, default=30., help="Concurrent stream test duration (default: 30 seconds)")
    parser.add_argument("--no-preview", action="store_true", help="Disable the local OpenCV preview window")
    parser.add_argument("--skip-board", action="store_true", help="Skip board verification and report extrinsics as UNKNOWN")
    parser.add_argument("--record", action="store_true", help="Launch the existing LeRobot recorder after camera checks")
    parser.add_argument("--resume", action="store_true", help="Append to a compatible existing dataset")
    parser.add_argument("--dataset-root", type=Path, help="Dataset directory for this run")
    parser.add_argument("--repo-id", help="Dataset repository ID for this run, e.g. local/my_task")
    parser.add_argument("--allow-unverified-calibration", action="store_true", help="Explicitly accept RGB recording with unverified extrinsics")
    parser.add_argument("--preview-root", type=Path, default=DEFAULT_PREVIEW_ROOT, help="Existing USC camera preview project")
    parser.add_argument("--calibration-python", type=Path, help="Existing calibration environment Python")
    parser.add_argument("--state-dir", type=Path, default=Path.home()/".local/state/xarm-preflight", help="Reports, generated configurations and saved selection")
    parser.add_argument("--inventory-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--board-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inventory_worker or args.board_worker:
        return worker(args)
    if not 1 <= args.seconds <= 300:
        parser.error("--seconds must be between 1 and 300.")
    args.preview_root = args.preview_root.expanduser().resolve()
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Cancelled. Camera resources have been released.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print("FAIL: "+str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
