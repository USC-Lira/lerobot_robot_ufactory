"""Camera-only checks and session configuration; never constructs a robot."""

import copy
import json
import os
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path


ROLES = ("front", "overhead", "side", "near_side", "closeup", "rear")
PROFILE_KEYS = ("fx", "fy", "cx", "cy", "coeffs", "distortion_model", "image_size")


def find_v4l_rgb(paths, run=subprocess.run):
    """A physical RealSense device has depth/metadata nodes as well as RGB."""
    for path in paths:
        try:
            result = run(["v4l2-ctl", "-d", str(path), "--list-formats-ext"],
                         text=True, capture_output=True, timeout=3, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and "YUYV" in result.stdout and "1280x720" in result.stdout:
            return str(path)
    return None


def select_cameras(text, inventory):
    numbers = [int(value.strip()) for value in text.split(",") if value.strip()]
    by_number = {c["number"]: c for c in inventory}
    if not numbers or len(numbers) != len(set(numbers)):
        raise ValueError("Select one or more distinct camera numbers.")
    if any(number not in by_number for number in numbers):
        raise ValueError("Unknown camera number. Use the numbers in the camera list.")
    chosen = [copy.deepcopy(by_number[number]) for number in numbers]
    if len({c["serial"] for c in chosen}) != len(chosen):
        raise ValueError("Two selections refer to the same physical camera.")
    missing = [str(c["number"]) for c in chosen if not c["connected"]]
    if missing:
        raise ValueError("Selected cameras are not physically detected: " + ", ".join(missing))
    if any(c['backend'] != 'realsense' and not c.get('device_path') for c in chosen):
        raise ValueError("A selected camera has no supported 1280x720 RGB interface. Check its V4L2 formats.")
    return chosen


def camera_config(spec):
    common = {"width": 1280, "height": 720, "fps": spec["fps"]}
    if spec["backend"] == "realsense":
        return {"type": "intelrealsense", "serial_number_or_name": spec["serial"], **common}
    return {"type": "opencv", "index_or_path": spec["device_path"], "fourcc": "YUYV", **common}


def session_config(original, chosen):
    """Filter before device construction, feature generation and dataset creation."""
    result = copy.deepcopy(original)
    robot = result["robot"]
    prefix = ""
    if robot.get("type") == "uf::multiple_robot":
        children = robot["robots"]
        owner = next((key for key, value in children.items() if value.get("cameras")), next(iter(children)))
        for child in children.values():
            child["cameras"] = {}
        robot = children[owner]
        prefix = owner + "."
    # Preserve established aliases for already configured serials.
    original_robot = original["robot"]
    owners = original_robot.get("robots", {"single": original_robot}).values()
    aliases = {str(value.get("serial_number_or_name")): key
               for owner in owners for key, value in owner.get("cameras", {}).items()}
    names = [aliases.get(c["serial"], c["key"]) for c in chosen]
    if len(set(names)) != len(names):
        raise ValueError("Camera aliases must be distinct in the recording configuration.")
    robot["cameras"] = {name: camera_config(spec) for name, spec in zip(names, chosen, strict=True)}
    result["dataset"]["fps"] = min(c["fps"] for c in chosen)
    # AV1 startup held up live camera readers on this workstation. Keep explicit
    # user encoder choices; otherwise use the tested low-latency CPU H.264 profile.
    if not result["dataset"].get("rgb_encoder"):
        result["dataset"]["rgb_encoder"] = {"vcodec": "h264", "preset": "ultrafast",
            "crf": 23, "g": 30, "extra_options": {"tune": "zerolatency"}}
    result["dataset"].setdefault("encoder_threads", 2)
    return result, {"observation.images." + prefix + name: [720, 1280, 3] for name in names}


def check_dataset(config, features, resume=False):
    root = config["dataset"].get("root")
    if not root:
        raise ValueError("Set dataset.root explicitly before recording.")
    root = Path(root).expanduser()
    if not root.exists():
        if resume:
            raise ValueError("Cannot resume: dataset.root does not exist.")
        return
    if not resume:
        raise ValueError("dataset.root already exists. Use --resume, or choose a new --dataset-root and --repo-id.")
    info = json.loads((root / "meta/info.json").read_text())
    images = {key: list(value["shape"]) for key, value in info["features"].items()
              if key.startswith("observation.images.")}
    if images != features or info["fps"] != config["dataset"]["fps"]:
        raise ValueError("Camera selection, image size or dataset FPS changed. Start a new dataset.")


def summarize_samples(times, duration, target_fps, timeouts=0, error=None, tail=0.):
    gaps = [b-a for a, b in zip(times, times[1:], strict=False)]
    maximum = max([tail, *gaps], default=duration)
    fps = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 0.
    status = "FAIL" if error or len(times) < 2 or maximum >= 1. else "PASS"
    if status == "PASS" and (fps < .95*target_fps or timeouts or maximum > .25):
        status = "WARN"
    return {"status": status, "effective_fps": round(fps, 3), "target_fps": target_fps,
            "frames": len(times), "duration_s": round(duration, 3), "timeouts": timeouts,
            "max_no_new_frame_ms": round(maximum*1000, 2), "error": error,
            "measurement": "fresh frames delivered by the recording camera driver; not an exact native drop count"}


def make_camera(spec):
    # Import only camera modules: no robot or teleoperator factory is involved.
    if spec["backend"] == "realsense":
        from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
        cfg = camera_config(spec)
        cfg.pop("type")
        return RealSenseCamera(RealSenseCameraConfig(**cfg))
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    cfg = camera_config(spec)
    cfg.pop("type")
    return OpenCVCamera(OpenCVCameraConfig(**cfg))


class CameraSession:
    """One fast reader per camera; preview rendering never holds up capture."""

    def __init__(self, specs, factory=make_camera, required_serials=None):
        self.specs, self.factory = specs, factory
        self.cameras, self.latest, self.samples, self.errors, self.timeouts = {}, {}, {}, {}, {}
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.threads = []
        self.required_serials = set(required_serials) if required_serials is not None else {c["serial"] for c in specs}

    def __enter__(self):
        try:
            for spec in self.specs:
                serial = spec["serial"]
                camera = self.factory(spec)
                self.cameras[serial] = camera  # Includes partially connected cameras for cleanup.
                print(f"Opening camera {spec['number']} ({serial})...", flush=True)
                try:
                    camera.connect(warmup=False)
                except Exception as exc:
                    if serial in self.required_serials:
                        raise
                    self.errors[serial] = str(exc)
                    print(f"WARN: Auxiliary camera {spec['number']} could not be opened: {exc}", flush=True)
                    try:
                        camera.disconnect()
                    except Exception:
                        pass
                    self.cameras.pop(serial)
                    continue
                self.samples[serial], self.timeouts[serial] = [], 0
                thread = threading.Thread(target=self._read, args=(serial,), daemon=True)
                self.threads.append(thread)
                thread.start()
            self.specs = [spec for spec in self.specs if spec["serial"] in self.cameras]
            return self
        except BaseException:
            self.close()
            raise

    def _read(self, serial):
        import numpy as np
        camera = self.cameras[serial]
        while not self.stop.is_set():
            try:
                image = camera.async_read(timeout_ms=200)
                now = time.monotonic()
                if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
                    raise ValueError("Expected an unrotated 1280x720 RGB uint8 frame.")
                with self.lock:
                    self.latest[serial] = (image.copy(), now)
                    self.samples[serial].append(now)
            except TimeoutError:
                with self.lock:
                    self.timeouts[serial] += 1
                self.stop.wait(.01)
            except Exception as exc:
                with self.lock:
                    self.errors[serial] = str(exc)
                return

    def snapshot(self, serial):
        with self.lock:
            value = self.latest.get(serial)
            return None if value is None else (value[0].copy(), value[1])

    def measure(self, seconds, preview=True):
        import cv2
        import numpy as np
        # Start measurements after warmup; all selected streams remain open concurrently.
        warmup = time.monotonic()+3.
        while time.monotonic() < warmup:
            time.sleep(.05)
        with self.lock:
            for serial in self.cameras:
                self.samples[serial] = []
                self.timeouts[serial] = 0
        start = time.monotonic()
        show = preview and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        try:
            while time.monotonic()-start < seconds:
                if show:
                    tiles = []
                    for spec in self.specs:
                        shot = self.snapshot(spec["serial"])
                        tile = np.zeros((205, 320, 3), np.uint8)
                        if shot:
                            tile[25:] = cv2.cvtColor(cv2.resize(shot[0], (320, 180)), cv2.COLOR_RGB2BGR)
                        cv2.putText(tile, f"{spec['number']}: {spec['key']} ({spec['fps']} fps)",
                                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
                        tiles.append(tile)
                    cv2.imshow("xArm Camera Preflight - Q to cancel", np.hstack(tiles))
                    if cv2.waitKey(1) & 255 in (ord('q'), 27):
                        raise KeyboardInterrupt
                time.sleep(.05)
        finally:
            if show:
                cv2.destroyAllWindows()
        end = time.monotonic()
        with self.lock:
            results = {spec["serial"]: summarize_samples(
                self.samples[spec["serial"]], end-start, spec["fps"], self.timeouts[spec["serial"]],
                self.errors.get(spec["serial"]),
                end-max(start, self.samples[spec["serial"]][-1]) if self.samples[spec["serial"]] else end-start,
            ) for spec in self.specs}
            for serial, row in results.items():
                times = self.samples[serial]
                head = times[0]-start if times else end-start
                row["max_no_new_frame_ms"] = max(row["max_no_new_frame_ms"], round(head*1000, 2))
                if head >= 1.:
                    row["status"] = "FAIL"
                elif head > .25 and row["status"] == "PASS":
                    row["status"] = "WARN"
            return results

    def factories(self):
        import pyrealsense2 as rs
        result = {}
        for spec in self.specs:
            if spec["backend"] != "realsense":
                continue
            camera = self.cameras[spec["serial"]]
            intr = camera.rs_profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            result[spec["serial"]] = {"serial": spec["serial"], "model": spec["model"],
                "fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy,
                "coeffs": list(intr.coeffs), "distortion_model": str(intr.model),
                "image_size": [intr.width, intr.height], "fps": spec["fps"],
                "intrinsics_optimized": False, "source": "active recording-driver RGB stream profile"}
        return result

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=1.)
        failures = []
        for camera in self.cameras.values():
            try:
                camera.disconnect()
            except Exception as exc:
                failures.append(str(exc))
        if failures:
            print("WARN: Camera cleanup: " + "; ".join(failures), flush=True)

    def __exit__(self, *_):
        self.close()


def preview_status():
    with urllib.request.urlopen("http://127.0.0.1:8765/api/capture", timeout=3) as response:
        return json.load(response)


@contextmanager
def preview_handoff(run=subprocess.run, status=preview_status):
    """Restore only a previously active service, including on SIGINT/record failure."""
    command = ["systemctl", "--user"]
    active = run(command+["is-active", "--quiet", "usc-camera-preview.service"], check=False).returncode == 0
    stopped = False
    if not active:
        try:
            status()
        except OSError:
            pass  # No preview is running anywhere: the cameras are free.
        else:
            raise RuntimeError("The camera preview is running, but not as this account's "
                               "usc-camera-preview service (probably another account's). "
                               "Ask its owner to stop it, then retry.")
    try:
        if active:
            state = status()  # An unavailable control endpoint is not proof that stopping is safe.
            if state.get("episode") or state.get("job", {}).get("state") not in ("idle", "passed", "failed"):
                raise RuntimeError("Camera preview is busy. Wait for its current operation to finish.")
            print("Pausing camera preview to release the selected cameras...", flush=True)
            stopped = True  # Also restore if stop is interrupted or returns an error.
            run(command+["stop", "usc-camera-preview.service"], check=True, timeout=185)
        yield
    finally:
        if active and stopped:
            print("Restoring camera preview...", flush=True)
            run(command+["start", "usc-camera-preview.service"], check=True, timeout=30)
