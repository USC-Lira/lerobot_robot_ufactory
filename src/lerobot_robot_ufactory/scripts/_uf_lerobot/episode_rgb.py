"""Native RealSense RGB acquisition and per-episode video writers."""

import logging
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import av
import numpy as np

from .episode import CAMERA_RIG_FRAME, ENCODING, MAX_AGE_NS


class RGBVideo:
    def __init__(self, path, spec):
        self.path, self.spec = path, spec
        self.pending = Queue(maxsize=max(4, spec["fps"] // 2))
        self.stop = Event()
        self.error = None
        self.timestamps = []
        self.timestamp_sources = []
        self.latest = None
        self.dropped = {"device_counter_gaps": 0, "encoder_queue": 0,
                        "unusable_timestamp": 0, "repeated_or_reversed_counter": 0, "counter_resets": 0}
        self.last_number = None
        self.thread = Thread(target=self._encode, name=f"encode-{spec['id']}")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        # The encoder writes into the episode's temporary folder, which is
        # deleted right after this. A Ctrl+C must not cut the wait short.
        interrupted = None
        while self.thread.is_alive():
            try:
                self.thread.join()
            except KeyboardInterrupt as exc:
                interrupted = exc
        if interrupted is not None:
            raise interrupted

    def add(self, image, relative_ns, number, uses_capture_time):
        if self.last_number is not None:
            self.dropped["device_counter_gaps"] += number - self.last_number - 1
        self.last_number = number
        try:
            self.pending.put_nowait(image)
        except Full:
            self.dropped["encoder_queue"] += 1
            return
        self.latest = (len(self.timestamps), relative_ns, image)
        self.timestamps.append(relative_ns)
        self.timestamp_sources.append(int(uses_capture_time))

    def _encode(self):
        try:
            with av.open(str(self.path), "w", format="mp4") as output:
                stream = output.add_stream("libx264", rate=self.spec["fps"])
                stream.width, stream.height = self.spec["intrinsics"]["image_size"]
                stream.pix_fmt = ENCODING["pixel_format"]
                stream.codec_context.thread_count = 2
                stream.options = {"preset": ENCODING["preset"], "crf": str(ENCODING["crf"]),
                                  "tune": ENCODING["tune"]}
                index = 0
                while True:
                    try:
                        image = self.pending.get(timeout=0.05)
                    except Empty:
                        # A last frame may arrive between the timeout and the stop check.
                        # Nothing is added once stop is set, so re-check the queue too.
                        if self.stop.is_set() and self.pending.empty():
                            break
                        continue
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts = index
                    for packet in stream.encode(frame):
                        output.mux(packet)
                    index += 1
                for packet in stream.encode():
                    output.mux(packet)
        except Exception as exc:
            self.error = exc


def describe_camera(spec, intrinsics, clock, board_status):
    camera_id = spec["id"]
    width, height = intrinsics["image_size"]
    optical = camera_id + "_rgb_optical"
    fx, fy, cx, cy = (intrinsics[key] for key in ("fx", "fy", "cx", "cy"))
    distortion = intrinsics["distortion_model"].removeprefix("distortion.")
    host = {"clock_source_id": "host", "semantics": "host_monotonic_at_sdk_queue_dequeue"}
    sources = {"0": host, "1": {"clock_source_id": camera_id, "semantics": "sdk_global_frame_time"}} if clock else {"0": host}
    rgb_clock = {"clock_source_id": camera_id, "fallback_clock_source_id": "host"} if clock else {"clock_source_id": "host"}
    descriptor = {
        "role": spec.get("role", "external"), "hardware_id": spec["serial"], "parent_frame": CAMERA_RIG_FRAME,
        "calibration_id": spec["calibration_id"], "board_check_status": board_status,
        "modalities": {
            "rgb": {
                "file": f"videos/{camera_id}.mp4", "hdf5_group": f"/cameras/{camera_id}/rgb",
                "step_frame_index_path": f"/steps/cameras/{camera_id}/rgb/frame_index",
                "width": width, "height": height, "decoded_color_order": "rgb",
                "nominal_rate_hz": spec["fps"], **rgb_clock,
                "timestamp_semantics": "sdk_global_frame_time_or_host_receive" if clock else "host_receive",
                "timestamp_source_path": f"/cameras/{camera_id}/rgb/timestamp_source",
                "timestamp_source_values": sources,
                "frame_selection": "latest_available", "max_age_ns": MAX_AGE_NS,
                "optical_frame": optical, "encoding": ENCODING,
                "intrinsics": {"K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]],
                               "distortion_model": distortion, "distortion_coefficients": intrinsics["coeffs"],
                               "source": "active RealSense RGB profile",
                               "matches_extrinsics_archive": intrinsics.get("matches_archive", True),
                               "rectified": False},
            }
        },
    }
    transform = {"parent_frame": CAMERA_RIG_FRAME, "child_frame": optical, "type": "static",
                 "T_parent_child": spec["transform"]}
    return descriptor, transform


class CameraRig:
    def __init__(self, specs, board_status):
        self.specs, self.board_status = specs, board_status
        self.stop = Event()
        self.lock = Lock()
        self.readers = []
        self.descriptions = {}
        self.errors = {}
        self.active = None

    def __enter__(self):
        try:
            for spec in self.specs:
                thread = Thread(target=self._read, args=(spec,), name=f"read-{spec['id']}")
                thread.start()
                self.readers.append(thread)
            deadline = time.monotonic() + 8
            while len(self.descriptions) < len(self.specs):
                self.check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("Selected RGB cameras did not start within 8 seconds.")
                self.stop.wait(0.025)
            self.check()
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        self.stop.set()
        for thread in self.readers:
            thread.join()

    def failed(self, videos=None):
        """True once any camera or video writer has failed; used to stop the arm."""
        with self.lock:
            if self.errors:
                return True
        return any(writer.error is not None for writer in (videos or {}).values())

    def check(self):
        with self.lock:
            if self.errors:
                camera, exc = next(iter(self.errors.items()))
                raise ConnectionError(f"RGB camera {camera} failed: {exc}") from exc

    @staticmethod
    def check_writers(videos):
        for camera_id, writer in videos.items():
            if writer.error is not None:
                raise OSError(f"Video writer for {camera_id} failed: {writer.error}") from writer.error

    @contextmanager
    def capture(self, episode):
        with ExitStack() as cleanup:
            videos = {
                spec["id"]: cleanup.enter_context(
                    RGBVideo(episode.temporary / "videos" / f"{spec['id']}.mp4", spec)
                ) for spec in self.specs
            }
            with self.lock:
                episode.origin_ns = time.monotonic_ns()
                episode.started_at = datetime.now(timezone.utc)
                self.active = (episode.origin_ns, videos)
            try:
                yield videos
            finally:
                with self.lock:
                    episode.duration_ns = time.monotonic_ns() - episode.origin_ns
                    self.active = None

    def select(self, videos, include_images=False):
        self.check()
        self.check_writers(videos)
        with self.lock:
            stamp = time.monotonic_ns()
            origin, _ = self.active
            references, images = {}, {}
            for camera_id, writer in videos.items():
                references[camera_id] = -1
                if writer.latest is not None:
                    index, time_ns, image = writer.latest
                    if 0 <= stamp - origin - time_ns <= MAX_AGE_NS:
                        references[camera_id] = index
                        if include_images:
                            images[camera_id] = image
        return stamp, references, images

    def results(self, videos, duration_ns):
        results = {}
        for camera_id, writer in videos.items():
            descriptor, transform, clock = self.descriptions[camera_id]
            timestamps = writer.timestamps if writer.error is None else []
            sources = writer.timestamp_sources if writer.error is None else []
            gaps = np.diff([0, *timestamps, duration_ns])
            timing = {
                "longest_gap_ns": int(gaps.max()),
                "gaps_over_1_5_frame_periods": int(np.sum(gaps > 1.5e9 / writer.spec["fps"])),
                "recorded_frames_per_second": len(timestamps) * 1e9 / duration_ns,
                "host_receive_frames": sources.count(0),
            }
            results[camera_id] = {
                "descriptor": {**descriptor, "dropped_frames": writer.dropped, "recording_timing": timing},
                "transform": transform, "clock": clock, "timestamps": timestamps,
                "timestamp_sources": sources,
                "reference_serial": writer.spec["reference_serial"],
            }
            if writer.error is not None:
                results[camera_id]["encoding_error"] = str(writer.error)
        return results

    def _publish(self, camera_id, stamp, number, frame, *, reset=False, uses_capture_time=False):
        with self.lock:
            active = self.active
        if active is None or stamp < active[0]:
            return
        # Detach from the SDK frame pool before enqueuing. Drop late arrivals
        # if the episode ended while copying the frame.
        image = np.asanyarray(frame.get_data()).copy()
        with self.lock:
            if self.active is active:
                writer = active[1][camera_id]
                if reset:
                    writer.dropped["counter_resets"] += 1
                    writer.last_number = None
                writer.add(image, stamp - active[0], number, uses_capture_time)

    def _note_rejected_frame(self, camera_id, reason):
        with self.lock:
            if self.active is not None:
                self.active[1][camera_id].dropped[reason] += 1

    def _read(self, spec):
        camera_id = spec["id"]
        started = False
        try:
            import pyrealsense2 as rs

            pipeline = rs.pipeline()
            configuration = rs.config()
            configuration.enable_device(spec["serial"])
            width, height = spec["intrinsics"]["image_size"]
            configuration.enable_stream(rs.stream.color, width, height, rs.format.rgb8, spec["fps"])
            frames = rs.frame_queue(max(2, round(spec["fps"] * .2)), keep_frames=True)
            profile = pipeline.start(configuration, queue=frames)
            started = True
            for sensor in profile.get_device().query_sensors():
                if sensor.supports(rs.option.global_time_enabled):
                    sensor.set_option(rs.option.global_time_enabled, 1.0)
            stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
            intr = stream.get_intrinsics()
            intrinsics = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy,
                          "coeffs": list(intr.coeffs), "distortion_model": str(intr.model),
                          "image_size": [intr.width, intr.height]}
            archive = spec["intrinsics"]
            if (intrinsics["image_size"] != [width, height] or stream.fps() != spec["fps"]
                    or str(intr.model).removeprefix("distortion.")
                    != archive["distortion_model"].removeprefix("distortion.")):
                raise ValueError("Live RGB dimensions, rate or distortion model differ from the calibrated profile.")
            keys = ("fx", "fy", "cx", "cy", "coeffs")
            if any(not np.isfinite(intrinsics[key]).all() for key in keys) or min(intr.fx, intr.fy) <= 0:
                raise ValueError("Live RGB intrinsics are invalid.")
            # Factory intrinsics can change while the camera remains on the
            # same mount. Save the actual pixel intrinsics and keep the
            # archived mounting transform with its calibration provenance.
            intrinsics["matches_archive"] = all(
                np.allclose(intrinsics[key], archive[key], atol=1e-3, rtol=1e-6) for key in keys
            )
            if not intrinsics["matches_archive"]:
                logging.warning("Camera %s: active RGB intrinsics differ from the extrinsics archive.", camera_id)

            clock = {
                "mapping": "sdk_global_wall_time_minus_paired_host_wall_monotonic_offset",
                "timestamp_domain": "realsense_global_time", "source_unit": "ms",
                "fallback_clock_source_id": "host",
                "host_receive_when": "capture time missing, unmappable, or out of order",
            }
            descriptor, transform = describe_camera(spec, intrinsics, clock, self.board_status)
            last_usable = time.monotonic()
            last_stamp = last_number = last_bridge = None
            while not self.stop.is_set():
                ready, received = frames.try_wait_for_frame(250)
                now = time.monotonic()
                if now - last_usable > 2:
                    raise TimeoutError("No usable RGB frames for 2 seconds.")
                if not ready:
                    continue
                receipt = time.monotonic_ns()
                bridge = time.time_ns() - receipt
                frame = received.as_frameset().get_color_frame() if received.is_frameset() else received.as_video_frame()
                if not frame:
                    continue
                number = int(frame.get_frame_number())
                capture_ns = mapped_realsense_time(frame, bridge, receipt, rs.timestamp_domain.global_time)
                stamp, uses_capture_time = select_frame_time(capture_ns, receipt, bridge, last_stamp, last_bridge)
                if last_stamp is not None and stamp <= last_stamp:
                    self._note_rejected_frame(camera_id, "unusable_timestamp")
                    continue
                counter_reset = False
                if last_number is not None and number <= last_number:
                    counter_reset = number < last_number and stamp - last_stamp > 2e9 / spec["fps"]
                    if not counter_reset:
                        self._note_rejected_frame(camera_id, "repeated_or_reversed_counter")
                        continue
                if last_number is None:
                    with self.lock:
                        self.descriptions[camera_id] = descriptor, transform, clock
                last_number, last_stamp, last_bridge = number, stamp, bridge
                last_usable = now
                self._publish(camera_id, stamp, number, frame, reset=counter_reset,
                              uses_capture_time=uses_capture_time)
        except Exception as exc:
            with self.lock:
                self.errors[camera_id] = exc
        finally:
            if started:
                pipeline.stop()


def mapped_realsense_time(frame, bridge, receipt, global_domain):
    if frame.get_frame_timestamp_domain() != global_domain:
        return None
    timestamp = frame.get_timestamp()
    if not np.isfinite(timestamp):
        return None
    mapped = round(timestamp * 1_000_000) - bridge
    return mapped if 0 <= receipt - mapped <= 250_000_000 else None


def select_frame_time(capture_ns, receipt_ns, bridge, previous_ns, previous_bridge):
    if (capture_ns is not None and (previous_ns is None or capture_ns > previous_ns)
            and (previous_bridge is None or abs(bridge - previous_bridge) <= 5_000_000)):
        return capture_ns, True
    return receipt_ns, False
