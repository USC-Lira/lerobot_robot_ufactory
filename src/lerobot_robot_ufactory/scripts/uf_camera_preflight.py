"""Camera preflight and recording entry points for the lab xArm setup."""

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

# This file also runs as a helper under the camera project's own Python, which does not
# have this package installed: import lerobot_robot_ufactory only inside functions.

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
    if args.episode_calibration_worker:
        print(json.dumps(calibration_archive(root), allow_nan=False))
        return 0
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


def query_camera_devices(rs):
    """Preview may still be reopening USB devices after the previous recording."""
    for attempt in range(4):
        try:
            return {d.get_info(rs.camera_info.serial_number): d.get_info(rs.camera_info.name)
                    for d in rs.context().query_devices()}
        except RuntimeError as exc:
            if attempt == 3:
                raise RuntimeError("Camera enumeration failed. Wait for camera preview to settle, then retry.") from exc
            print("Camera devices are still initializing; retrying...", flush=True)
            time.sleep(.5 * (attempt + 1))


def inventory(args):
    from lerobot_robot_ufactory.utils.camera_preflight import ROLES, find_v4l_rgb
    import pyrealsense2 as rs
    entries = run_worker(args, "--inventory-worker")
    devices = query_camera_devices(rs)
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


def record(config_path, resume, *, collection_context=None):
    from lerobot_robot_ufactory.utils.stop_signals import STOP_SIGNALS, detach_from_terminal
    command = [str(Path(sys.executable).with_name("uf-lerobot-record")), "--config_path="+str(config_path)]
    if resume:
        command.append("-r")
    if collection_context is not None:
        command.extend(["--collection-context", str(collection_context)])
    process = None
    stopping = None
    stop_forwarded = False
    previous = {sig: signal.getsignal(sig) for sig in STOP_SIGNALS}

    def request_child_stop():
        nonlocal stop_forwarded
        if stop_forwarded:
            return
        stop_forwarded = True
        try:
            process.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass  # The recorder exited as the cancellation was delivered.

    def stop(signum, _frame):
        nonlocal stopping
        if signum == signal.SIGHUP:
            detach_from_terminal()
        if stopping is None:
            stopping = time.monotonic()
            print("Stopping the recorder and waiting for dataset finalization...", flush=True)
            if process is not None:
                request_child_stop()

    try:
        for sig in previous:
            signal.signal(sig, stop)
        process = subprocess.Popen(command)
        if stopping is not None:
            request_child_stop()
        while True:
            try:
                code = process.wait(timeout=.5)
                if stopping is not None and code in (0, 130, -signal.SIGINT, -signal.SIGTERM):
                    raise KeyboardInterrupt
                return code
            except subprocess.TimeoutExpired:
                if stopping is not None and time.monotonic() - stopping > 60:
                    process.kill()
                    return process.wait(timeout=30)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)



def confirm(prompt):
    return sys.stdin.isatty() and input(prompt).strip().lower() in ("y", "yes")


def optional_check(value, prompt):
    return confirm(prompt) if value is None else value


@contextmanager
def operation_lock(state):
    """One camera preflight or recording at a time on this computer, across all accounts."""
    from lerobot_robot_ufactory.utils.system_lock import LockBusy, acquire_lock, release_lock
    state.mkdir(parents=True, exist_ok=True)
    try:
        lock = acquire_lock("xarm-cameras")
    except LockBusy:
        raise RuntimeError("Another xArm camera preflight or recording is already running on this "
                           "computer (possibly from another account).") from None
    try:
        yield
    finally:
        release_lock(lock)


def make_run_folder(state, category="runs"):
    folder = state/category/(time.strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    return folder


def recording_config(args, chosen):
    import yaml
    from lerobot_robot_ufactory.utils.camera_preflight import session_config
    original = yaml.safe_load(args.config_path.expanduser().resolve().read_text())
    config, features = session_config(original, chosen)
    if args.dataset_root:
        config["dataset"]["root"] = str(args.dataset_root.expanduser().resolve())
    if args.repo_id:
        config["dataset"]["repo_id"] = args.repo_id
    return config, features


def check_gello_ports(config, config_path):
    """Catch an unedited GELLO port placeholder before the camera preview is paused."""
    teleop = config.get("teleop") or {}
    ports = [teleop.get("port")] + [child.get("port") for child in (teleop.get("teleops") or {}).values()]
    for port in filter(None, ports):
        if "REPLACE" in port:
            raise ValueError(f"Set teleop.port in {config_path} to the GELLO's /dev/serial/by-id/... path "
                             f"(it is still {port}).")


def record_saved(args, devices, sdk):
    """Reuse the selection, but read current robot/task/dataset settings on every launch."""
    import yaml
    from lerobot_robot_ufactory.utils.camera_preflight import check_dataset, preview_handoff, select_cameras
    state = args.state_dir.expanduser().resolve()
    saved = state/"selection.json"
    if not saved.exists():
        raise ValueError("No saved camera selection. Run uf-camera-preflight first.")
    selection = json.loads(saved.read_text())
    report_file = selection.get("preflight_report")
    if not report_file or not Path(report_file).is_file():
        raise ValueError("Run uf-camera-preflight once to prepare a reusable camera selection.")
    preflight = json.loads(Path(report_file).read_text())
    if (not preflight.get("ready_for_recording") or preflight["status"] in ("FAIL", "CANCELLED", "RUNNING")
            or any(s["status"] == "FAIL" for s in preflight.get("streams", {}).values())):
        raise ValueError("The latest preflight did not prepare a usable selection. Run uf-camera-preflight again.")
    serials = selection["serials"]
    if serials != [c["serial"] for c in preflight["selected_cameras"]]:
        raise ValueError("Camera selection and preflight report disagree. Run uf-camera-preflight again.")
    by_serial = {c["serial"]: c for c in devices}
    missing = [s for s in serials if s not in by_serial or not by_serial[s]["connected"]]
    if missing:
        raise ValueError("Saved cameras are not connected: "+", ".join(missing)+". Reconnect them or rerun preflight.")
    chosen = select_cameras(",".join(str(by_serial[s]["number"]) for s in serials), devices)
    for current, checked in zip(chosen, preflight["selected_cameras"], strict=True):
        if any(current[k] != checked[k] for k in ("serial", "backend", "fps")):
            raise ValueError("A selected camera profile changed. Run uf-camera-preflight again.")
    config, features = recording_config(args, chosen)
    check_gello_ports(config, args.config_path)
    collection = None
    if args.format == "lerobot":
        check_dataset(config, features, args.resume)
    else:
        from lerobot_robot_ufactory.scripts._uf_lerobot.episode import (
            camera_setup, check_collection_root, validate_profile,
        )
        from lerobot_robot_ufactory.scripts._uf_lerobot.setup_config import (
            load_setups, match_setup, robot_camera_links, setups_folder,
        )

        setup = match_setup(config["robot"], load_setups(setups_folder(args.config_path)))
        validate_profile(config, setup)
        root = args.collection_root or os.environ.get("UF_COLLECTION_ROOT")
        if not root:
            raise ValueError("Set UF_COLLECTION_ROOT or pass --collection-root to the shared collection directory.")
        check_collection_root(Path(root).expanduser().resolve())
        if not sys.stdin.isatty():
            raise ValueError("Episode recording requires an interactive terminal to choose the user, task, and outcome.")
        board_status = preflight["extrinsics"]["status"]
        if board_status == "FAIL":
            raise ValueError("The board check failed. Verify the selected camera calibration before recording.")
        calibration_id, archive = run_worker(args, "--episode-calibration-worker")
        if board_status == "PASS" and preflight["extrinsics"].get("calibration_id") != calibration_id:
            raise ValueError("The active calibration changed after preflight. Rerun camera preflight.")
        links = robot_camera_links(setup, calibration_id, archive.get("reference_serial"))
        collection = {
            "root": str(Path(root).expanduser().resolve()), "board_status": board_status,
            "setup": setup, "cameras": camera_setup(chosen, calibration_id, archive, setup),
            "robot_camera": links,
        }
        print(f"Setup: {setup['setup_id']}")
        for robot_id, link in links.items():
            if link["status"] != "available":
                print(f"WARN: {setup['robots'][robot_id]['arm_id']}: {link['reason']}. Recordings will "
                      "declare the robot-to-camera link as unresolved (guide section 6).")
    folder = make_run_folder(state, "recordings")
    config_path, report_path = folder/"record.yaml", folder/"report.json"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    if collection is not None:
        collection_path = folder / "collection.json"
        write_json(collection_path, collection)
    report = {"status": "RUNNING", "preflight_report": str(report_file), "camera_sdk": sdk,
              "source_config": str(args.config_path.expanduser().resolve()),
              "recording_config": str(config_path), "selected_cameras": chosen,
              "started_unix": time.time(), "resume": args.resume, "format": args.format}
    write_json(report_path, report)
    print("Using saved cameras: "+", ".join(str(c["number"]) for c in chosen)+". Preflight checks will not run again.")
    if preflight["extrinsics"]["status"] != "PASS":
        print("Current camera geometry was not verified by a passing board check.")
    try:
        with preview_handoff():
            if collection is None:
                result = record(config_path, args.resume)
            else:
                result = record(config_path, False, collection_context=collection_path)
        report["recorder_exit_code"] = result
        report["status"] = {0: "COMPLETE", 130: "CANCELLED"}.get(result, "FAIL")
        return report["recorder_exit_code"]
    except KeyboardInterrupt:
        report["status"] = "CANCELLED"
        raise
    except Exception as exc:
        report.update(status="FAIL", error=str(exc))
        raise
    finally:
        report["finished_unix"] = time.time()
        write_json(report_path, report)


def preflight(args, devices, sdk):
    from lerobot_robot_ufactory.utils.camera_preflight import CameraSession, preview_handoff, select_cameras
    state = args.state_dir.expanduser().resolve()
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
    config, _ = recording_config(args, chosen)
    print("Selected cameras are physically connected: "+", ".join(str(c["number"]) for c in chosen))
    check_streams = optional_check(args.check_streams, f"Run the {args.seconds:g}-second stability check? [y/N]: ")
    check_board = optional_check(args.check_board, "Check saved extrinsics with the ChArUco board? [y/N]: ")
    folder = make_run_folder(state)
    report_path = folder/"report.json"
    report = {"schema_version": 2, "status": "RUNNING", "source_config": str(args.config_path.expanduser().resolve()),
              "selected_cameras": chosen, "dataset_fps": config["dataset"]["fps"],
              "started_unix": time.time(), "camera_sdk": sdk, "ready_for_recording": False,
              "streams": {c["serial"]: {"status": "SKIPPED"} for c in chosen},
              "extrinsics": {"status": "SKIPPED", "message": "Board verification was skipped."}}
    write_json(report_path, report)
    # Point to this attempt immediately, so failed/cancelled checks cannot leave an old PASS in use.
    write_json(saved, {"serials": [c["serial"] for c in chosen], "preflight_report": str(report_path)})
    try:
        if check_streams or check_board:
            check_specs = list(chosen)
            if len(chosen) == 1 and check_board:
                witnesses = [c for c in devices if c["connected"] and c["number"] in (1, 2, 3, 6)
                             and c["serial"] != chosen[0]["serial"]]
                if witnesses:
                    witness = min(witnesses, key=lambda c: (c["preview"] != "ACTIVE", c["number"]))
                    check_specs.append(witness)
                    print(f"Camera {witness['number']} will assist the extrinsics check only; it will not be recorded.")
            with preview_handoff():
                with CameraSession(check_specs, required_serials={c['serial'] for c in chosen}) as session:
                    if check_streams:
                        print(f"Testing selected cameras for {args.seconds:g} seconds...", flush=True)
                        measured = session.measure(args.seconds, not args.no_preview)
                        report["streams"] = {c["serial"]: measured[c["serial"]] for c in chosen}
                        report["check_streams"] = measured
                        for c in chosen:
                            m = measured[c["serial"]]
                            print(f"{m['status']}: Camera {c['number']}: {m['effective_fps']:.2f}/{m['target_fps']} fps, "
                                  f"{m['timeouts']} timeouts, longest gap {m['max_no_new_frame_ms']:.1f} ms")
                    if check_board:
                        if any(v['status'] == 'FAIL' for v in report['streams'].values()):
                            report['extrinsics'] = {'status': 'UNKNOWN', 'message': 'Resolve the camera stream fault before checking the board.'}
                        else:
                            report["extrinsics"] = board_check(args, session, chosen, folder)
                    report["auxiliary_camera_errors"] = {s: e for s, e in session.errors.items() if s not in {c['serial'] for c in chosen}}
                    for c in chosen:
                        if c["serial"] in session.errors:
                            report["streams"][c["serial"]] = {
                                "status": "FAIL", "error": session.errors[c["serial"]]}
        stream_status = [v["status"] for v in report["streams"].values()]
        ext = report["extrinsics"]
        if not check_streams:
            print("SKIPPED: Stream stability was not tested.")
        print(f"{ext['status']}: Extrinsics. "+ext.get("message", "Stationary-board checks passed."))
        consent = ext["status"] in ("PASS", "SKIPPED") or args.allow_unverified_calibration
        if not consent and "FAIL" not in stream_status:
            consent = confirm("Extrinsics are not verified. Save this selection for RGB recording? [y/N]: ")
        report["unverified_calibration_accepted"] = ext["status"] != "PASS" and consent
        report["ready_for_recording"] = "FAIL" not in stream_status and consent
        report["status"] = ("FAIL" if "FAIL" in stream_status else "WARN" if (
            "WARN" in stream_status or ext["status"] in ("FAIL", "UNKNOWN")) else
            "SKIPPED" if not check_streams and not check_board else "PASS")
        if report["ready_for_recording"]:
            print("Camera selection saved. Record as often as needed with:")
            import shlex
            command = ["uf-camera-record", "--config_path="+str(args.config_path)]
            for flag, value, default in (
                ("--state-dir", args.state_dir, Path.home()/".local/state/xarm-preflight"),
                ("--preview-root", args.preview_root, DEFAULT_PREVIEW_ROOT),
            ):
                if value.expanduser().resolve() != default.expanduser().resolve():
                    command.append(flag+"="+str(value))
            if args.calibration_python:
                command.append("--calibration-python="+str(args.calibration_python))
            if args.format != "episode":
                command.append("--format="+args.format)
            print("  "+shlex.join(command))
        else:
            print("Selection is not ready for recording. Resolve the reported issue and rerun preflight.")
        print(f"Report: {report_path}")
        return 2 if report["status"] == "FAIL" else 1 if not report["ready_for_recording"] or report["status"] == "WARN" else 0
    except KeyboardInterrupt:
        report.update(status="CANCELLED", ready_for_recording=False)
        raise
    except Exception as exc:
        report.update(status="FAIL", ready_for_recording=False, error=str(exc))
        raise
    finally:
        report["finished_unix"] = time.time()
        write_json(report_path, report)


def run(args):
    sdk = configure_sdk(args)
    devices = inventory(args)
    if not args.record_only:
        print("Camera inventory (physical presence and preview status are independent):")
        for c in devices:
            presence = "CONNECTED" if c["connected"] else "NOT DETECTED"
            print(f"  {c['number']}: {c['key']:<10} {c['model']:<8} {c['serial']} | {presence} | preview {c['preview']}")
    if args.list:
        return 0
    if args.config_path is None:
        raise ValueError("--config_path is required.")
    with operation_lock(args.state_dir.expanduser().resolve()):
        if args.record_only:
            return record_saved(args, devices, sdk)
        result = preflight(args, devices, sdk)
        if args.record:
            return record_saved(args, devices, sdk)
        return result


def parse_args(argv=None, record_only=False):
    parser = argparse.ArgumentParser(description=(
        "Record with the saved camera selection, without repeating preflight checks." if record_only else
        "Select cameras once; optionally check streaming stability and saved extrinsics."))
    parser.set_defaults(record_only=record_only, record=False, list=False, inventory_worker=False,
                        board_worker=None, episode_calibration_worker=False)
    parser.add_argument("--config_path", type=Path, help="Existing xArm recording YAML; never overwritten")
    parser.add_argument("--format", choices=("episode", "lerobot"), default="episode",
                        help="Output format (default: episode)")
    parser.add_argument("--collection-root", type=Path, help="Shared episode root; defaults to UF_COLLECTION_ROOT")
    parser.add_argument("--resume", action="store_true", help="Append to an existing --format=lerobot dataset")
    parser.add_argument("--dataset-root", type=Path, help="Dataset directory for this run")
    parser.add_argument("--repo-id", help="Dataset repository ID for this run, e.g. local/my_task")
    parser.add_argument("--preview-root", type=Path, default=DEFAULT_PREVIEW_ROOT, help="Existing USC camera preview project")
    parser.add_argument("--calibration-python", type=Path, help="Existing calibration environment Python")
    parser.add_argument("--state-dir", type=Path, default=Path.home()/".local/state/xarm-preflight", help="Reports and saved camera selection")
    if not record_only:
        parser.add_argument("--cameras", help="Comma-separated camera numbers; omit for interactive selection")
        parser.add_argument("--list", action="store_true", help="List physical cameras without pausing preview")
        parser.add_argument("--seconds", type=float, default=30., help="Optional stream test duration (default: 30 seconds)")
        parser.add_argument("--no-preview", action="store_true", help="Disable the local OpenCV preview window")
        streams = parser.add_mutually_exclusive_group()
        streams.add_argument("--check-streams", dest="check_streams", action="store_true", default=None, help="Run the stability check without asking")
        streams.add_argument("--skip-streams", dest="check_streams", action="store_false", help="Skip the stability check without asking")
        board = parser.add_mutually_exclusive_group()
        board.add_argument("--check-board", dest="check_board", action="store_true", default=None, help="Run the board check without asking")
        board.add_argument("--skip-board", dest="check_board", action="store_false", help="Skip the board check without asking")
        parser.add_argument("--allow-unverified-calibration", action="store_true", help="Accept RGB recording if a requested board check cannot verify extrinsics")
        parser.add_argument("--record", action="store_true", help="Also launch recording afterward; normally use uf-camera-record separately")
        parser.add_argument("--inventory-worker", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument("--board-worker", type=Path, help=argparse.SUPPRESS)
        parser.add_argument("--episode-calibration-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not record_only and not 1 <= args.seconds <= 300:
        parser.error("--seconds must be between 1 and 300.")
    if args.resume and not (record_only or args.record):
        parser.error("Use uf-camera-record --format=lerobot --resume to append without repeating preflight.")
    if (record_only or args.record) and args.format == "episode":
        if args.resume or args.dataset_root or args.repo_id:
            parser.error("--resume, --dataset-root, and --repo-id require --format=lerobot. "
                         "Episode runs create a new session under --collection-root or UF_COLLECTION_ROOT.")
    if args.format == "lerobot" and args.collection_root:
        parser.error("--collection-root belongs to --format=episode.")
    args.preview_root = args.preview_root.expanduser().resolve()
    return args


def main(record_only=False):
    args = parse_args(record_only=record_only)
    if args.inventory_worker or args.board_worker or args.episode_calibration_worker:
        return worker(args)
    from lerobot_robot_ufactory.utils.stop_signals import stop_on_signals
    try:
        with stop_on_signals():
            return run(args)
    except KeyboardInterrupt:
        print("Cancelled. Camera resources have been released.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print("FAIL: "+str(exc), file=sys.stderr)
        return 2


def record_main():
    return main(record_only=True)


if __name__ == "__main__":
    sys.exit(main())
