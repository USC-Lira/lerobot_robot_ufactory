"""Offline camera preflight tests: fake cameras, no robot connections."""

import copy
import json
import subprocess
from types import SimpleNamespace
from pathlib import Path

import pytest

from lerobot_robot_ufactory.utils.camera_preflight import (
    CameraSession, check_dataset, find_v4l_rgb, preview_handoff, select_cameras, session_config, summarize_samples,
)


def specs():
    return [dict(number=i, serial=str(i), key=key, model="test", backend="realsense",
                 fps=fps, connected=True, preview="ACTIVE") for i, key, fps in [(1, "front", 30), (2, "overhead", 15), (3, "side", 30)]]


def config():
    return {"robot": {"type": "uf::robot", "robot_ip": "do-not-connect", "start_joints": None,
                      "cameras": {"front": {"serial_number_or_name": "1"}}},
            "teleop": {"type": "uf::gello_teleop", "port": "do-not-open"},
            "dataset": {"fps": 30, "root": "/not-a-real-dataset", "single_task": "task"}}


def test_selection_is_distinct_and_physically_present():
    assert [c["serial"] for c in select_cameras("2,3", specs())] == ["2", "3"]
    for value in ["", "2,2", "7", "bad"]:
        with pytest.raises(ValueError):
            select_cameras(value, specs())
    missing = specs()
    missing[0]["connected"] = False
    with pytest.raises(ValueError, match="not physically"):
        select_cameras("1", missing)


def test_v4l_selection_uses_rgb_format_instead_of_depth_or_metadata_index():
    def query(command, **kwargs):
        formats = {'depth-index0': 'Z16 1280x720', 'metadata-index1': '',
                   'rgb-index5': 'YUYV Size: Discrete 1280x720'}
        return SimpleNamespace(returncode=0, stdout=formats[command[2]])
    assert find_v4l_rgb(['depth-index0', 'metadata-index1', 'rgb-index5'], query) == 'rgb-index5'
    assert find_v4l_rgb(['depth-index0', 'metadata-index1'], query) is None


def test_configuration_keeps_only_selected_views_and_preserves_robot():
    original = config()
    before = copy.deepcopy(original)
    generated, features = session_config(original, specs()[1:])
    assert set(generated["robot"]["cameras"]) == {"overhead", "side"}
    assert generated["dataset"]["fps"] == 15
    assert set(features) == {"observation.images.overhead", "observation.images.side"}
    assert generated["robot"]["start_joints"] is None
    assert generated["teleop"] == original["teleop"]
    assert original == before
    assert generated["dataset"]["rgb_encoder"]["vcodec"] == "h264"
    generated, _ = session_config(original, [specs()[2]])
    assert generated["dataset"]["fps"] == 30


def test_explicit_encoder_choice_is_preserved():
    original = config()
    original['dataset']['rgb_encoder'] = {'vcodec': 'hevc', 'preset': 'fast'}
    generated, _ = session_config(original, specs()[1:])
    assert generated['dataset']['rgb_encoder'] == original['dataset']['rgb_encoder']


def test_bimanual_filters_all_children_and_preserves_alias():
    original = config()
    child = original["robot"]
    original["robot"] = {"type": "uf::multiple_robot", "robots": {
        "arm216": copy.deepcopy(child), "arm239": copy.deepcopy(child)}}
    generated, features = session_config(original, [specs()[0]])
    assert set(features) == {"observation.images.arm216.front"}
    assert set(generated["robot"]["robots"]["arm216"]["cameras"]) == {"front"}
    assert not generated["robot"]["robots"]["arm239"]["cameras"]


def test_alias_collision_rejected():
    original = config()
    original["robot"]["cameras"] = {"side": {"serial_number_or_name": "1"}}
    with pytest.raises(ValueError, match="distinct"):
        session_config(original, [specs()[0], specs()[2]])


@pytest.mark.parametrize("fps", [15, 30])
def test_fresh_frame_rate_and_faults(fps):
    times = [i/fps for i in range(fps*3)]
    assert summarize_samples(times, 3, fps)["status"] == "PASS"
    assert summarize_samples(times, 3, fps, timeouts=1)["status"] == "WARN"
    assert summarize_samples(times, 3, fps, tail=.4)["status"] == "WARN"
    assert summarize_samples(times, 3, fps, tail=1.1)["status"] == "FAIL"
    assert summarize_samples(times, 3, fps, error="disconnected")["status"] == "FAIL"
    assert summarize_samples([], 3, fps)["status"] == "FAIL"
    assert summarize_samples([i/(fps*.8) for i in range(fps)], 2, fps)["status"] == "WARN"


def test_resume_rejects_changed_views_resolution_or_fps(tmp_path):
    generated, features = session_config(config(), specs()[1:])
    generated["dataset"]["root"] = str(tmp_path)
    (tmp_path/"meta").mkdir()
    info = {"fps": 15, "features": {k: {"shape": v, "dtype": "video"} for k, v in features.items()}}
    path = tmp_path/"meta/info.json"
    path.write_text(json.dumps(info))
    check_dataset(generated, features, True)
    with pytest.raises(ValueError, match="already exists"):
        check_dataset(generated, features, False)
    for changed in [{}, {**features, "observation.images.front": [720, 1280, 3]},
                    {k: [480, 640, 3] for k in features}]:
        with pytest.raises(ValueError, match="Start a new dataset"):
            check_dataset(generated, changed, True)
    generated["dataset"]["fps"] = 30
    with pytest.raises(ValueError, match="FPS changed"):
        check_dataset(generated, features, True)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError("capture failed")])
def test_preview_restores_after_cancellation_or_error(error):
    calls = []
    def run(command, **kwargs):
        calls.append(command[2])
        return SimpleNamespace(returncode=0)
    with pytest.raises(type(error)):
        with preview_handoff(run, lambda: {"job": {"state": "idle"}, "episode": None}):
            raise error
    assert calls == ["is-active", "stop", "start"]


def test_preview_busy_or_unavailable_is_never_stopped():
    calls = []
    def run(command, **kwargs):
        calls.append(command[2])
        return SimpleNamespace(returncode=0)
    with pytest.raises(RuntimeError, match="busy"):
        with preview_handoff(run, lambda: {"job": {"state": "running"}}):
            pytest.fail("Must not enter")
    assert calls == ["is-active"]
    calls.clear()
    def unavailable():
        raise OSError("control unavailable")
    with pytest.raises(OSError):
        with preview_handoff(run, unavailable):
            pytest.fail("Must not enter")
    assert calls == ["is-active"]


def test_preview_inactive_is_not_started():
    calls = []
    def run(command, **kwargs):
        calls.append(command[2])
        return SimpleNamespace(returncode=3)
    def not_running():
        raise OSError("connection refused")
    with preview_handoff(run, not_running):
        pass
    assert calls == ["is-active"]


def test_failed_service_stop_still_restores():
    calls = []
    def run(command, **kwargs):
        calls.append(command[2])
        if command[2] == "stop":
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(returncode=0)
    with pytest.raises(subprocess.CalledProcessError):
        with preview_handoff(run, lambda: {"job": {"state": "idle"}}):
            pytest.fail("Must not enter")
    assert calls == ["is-active", "stop", "start"]


def test_partial_camera_connection_failure_cleans_all_handles():
    cameras = []
    class FakeCamera:
        def connect(self, **kwargs):
            raise RuntimeError("Camera is occupied")
        def disconnect(self):
            self.closed = True
    def factory(spec):
        camera = FakeCamera()
        cameras.append(camera)
        return camera
    with pytest.raises(RuntimeError, match="occupied"):
        with CameraSession(specs(), factory):
            pytest.fail("Must not enter")
    assert all(c.closed for c in cameras)


def test_reader_reports_disconnect():
    class FakeCamera:
        def connect(self, **kwargs):
            pass
        def async_read(self, **kwargs):
            raise RuntimeError("unplugged")
        def disconnect(self):
            pass
    with CameraSession([specs()[0]], lambda _: FakeCamera()) as session:
        session.threads[0].join(timeout=1)
        assert session.errors["1"] == "unplugged"


def test_unavailable_auxiliary_camera_does_not_block_rgb():
    class FakeCamera:
        def __init__(self, serial):
            self.serial = serial
        def connect(self, **kwargs):
            if self.serial == "2":
                raise RuntimeError("occupied")
        def async_read(self, **kwargs):
            raise RuntimeError("fake reader finished")
        def disconnect(self):
            pass
    with CameraSession(specs()[:2], lambda s: FakeCamera(s["serial"]), required_serials={"1"}) as session:
        assert [s["serial"] for s in session.specs] == ["1"]
        assert "occupied" in session.errors["2"]


def test_help_is_english(capsys, monkeypatch):
    from lerobot_robot_ufactory.scripts import uf_camera_preflight
    monkeypatch.setattr("sys.argv", ["uf-camera-preflight", "--help"])
    with pytest.raises(SystemExit) as result:
        uf_camera_preflight.main()
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "--record" in output and "--cameras" in output
    assert not any("\u4e00" <= char <= "\u9fff" for char in output)


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    import yaml
    from contextlib import contextmanager
    from lerobot_robot_ufactory.utils import camera_preflight as checks
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    source = tmp_path / "source.yaml"
    original = config()
    original["dataset"]["root"] = str(tmp_path / "dataset")
    source.write_text(yaml.safe_dump(original))
    ctx = SimpleNamespace(cli=cli, source=source, state=tmp_path / "state", events=[],
                          stream_status="PASS", board_status="PASS", devices=specs(), recordings=[],
                          camera_open=False, preview_paused=False, camera_errors={})

    class FakeSession:
        errors = {}
        def __init__(self, devices, **kwargs):
            self.devices = devices
            self.errors = ctx.camera_errors
        def __enter__(self):
            ctx.events.append("open_cameras")
            ctx.camera_open = True
            return self
        def measure(self, *args):
            ctx.events.append("stability")
            return {c["serial"]: {"status": ctx.stream_status, "effective_fps": c["fps"],
                    "target_fps": c["fps"], "timeouts": 0, "max_no_new_frame_ms": 70.}
                    for c in self.devices}
        def __exit__(self, *args):
            ctx.camera_open = False
            ctx.events.append("close_cameras")

    @contextmanager
    def handoff():
        ctx.events.append("pause_preview")
        ctx.preview_paused = True
        try:
            yield
        finally:
            ctx.preview_paused = False
            ctx.events.append("restore_preview")

    def board(*args):
        ctx.events.append("board")
        return {"status": ctx.board_status, "message": "Fake board result."}

    def recorder(path, resume):
        assert not ctx.camera_open and ctx.preview_paused
        ctx.recordings.append((yaml.safe_load(path.read_text()), resume))
        ctx.events.append("record")
        return 0

    monkeypatch.setattr(checks, "CameraSession", FakeSession)
    monkeypatch.setattr(checks, "preview_handoff", handoff)
    monkeypatch.setattr(cli, "configure_sdk", lambda args: None)
    monkeypatch.setattr(cli, "inventory", lambda args: ctx.devices)
    monkeypatch.setattr(cli, "board_check", board)
    monkeypatch.setattr(cli, "record", recorder)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    ctx.args = lambda extra=(), record=False: cli.parse_args(
        ["--config_path", str(source), "--state-dir", str(ctx.state), "--format=lerobot",
         *([] if record else ["--cameras", "2,3"]), *extra], record_only=record)
    ctx.report = lambda: json.loads(Path(
        json.loads((ctx.state / "selection.json").read_text())["preflight_report"]).read_text())
    return ctx


@pytest.mark.parametrize("streams,board", [(False, False), (True, False), (False, True), (True, True)])
def test_optional_checks_are_independent_and_do_not_record(workflow, streams, board):
    w = workflow
    args = w.args(["--check-streams" if streams else "--skip-streams",
                   "--check-board" if board else "--skip-board"])
    assert w.cli.run(args) == 0
    assert ("stability" in w.events) is streams
    assert ("board" in w.events) is board
    assert not w.recordings
    assert not w.camera_open and not w.preview_paused
    report = w.report()
    assert report["ready_for_recording"]
    assert report["extrinsics"]["status"] == ("PASS" if board else "SKIPPED")
    assert {r["status"] for r in report["streams"].values()} == ({"PASS"} if streams else {"SKIPPED"})
    if not streams and not board:
        assert not w.events  # Presence/selection alone never opens cameras or stops preview.
        assert report["status"] == "SKIPPED"


def test_interactive_selection_asks_both_optional_questions_default_no(workflow, monkeypatch):
    w = workflow
    prompts = []
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    def answer(prompt):
        prompts.append(prompt)
        return "2,3" if prompt.startswith("Select cameras") else ""
    monkeypatch.setattr("builtins.input", answer)
    args = w.args()
    args.cameras = None
    assert w.cli.run(args) == 0
    assert len(prompts) == 3
    assert "stability check? [y/N]" in prompts[1]
    assert "extrinsics" in prompts[2]
    assert not w.events


def test_repeated_recording_reuses_selection_and_reads_current_dataset(workflow):
    import yaml
    w = workflow
    assert w.cli.run(w.args()) == 0
    prepared = (w.state / "selection.json").read_text()
    for i in range(2):
        original = yaml.safe_load(w.source.read_text())
        original["dataset"].update(root=str(w.state / f"new-{i}"), single_task=f"task-{i}")
        w.source.write_text(yaml.safe_dump(original))
        assert w.cli.run(w.args(record=True)) == 0
        recorded, resume = w.recordings[-1]
        assert recorded["dataset"]["single_task"] == f"task-{i}"
        assert recorded["dataset"]["root"].endswith(f"new-{i}")
        assert set(recorded["robot"]["cameras"]) == {"overhead", "side"}
        assert not resume
    assert (w.state / "selection.json").read_text() == prepared
    assert w.events == ["pause_preview", "record", "restore_preview"] * 2


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("status", ["UNKNOWN", "FAIL"])
def test_unverified_board_choice_is_made_once_at_preflight(workflow, accepted, status):
    w = workflow
    w.board_status = status
    flags = ["--check-board", *(["--allow-unverified-calibration"] if accepted else [])]
    assert w.cli.run(w.args(flags)) == 1
    assert w.report()["ready_for_recording"] is accepted
    assert w.report()["unverified_calibration_accepted"] is accepted
    if accepted:
        assert w.cli.run(w.args(record=True)) == 0
        assert w.cli.run(w.args(record=True)) == 0
        assert len(w.recordings) == 2
    else:
        with pytest.raises(ValueError, match="not prepare"):
            w.cli.run(w.args(record=True))
        assert not w.recordings


def test_failed_stream_invalidates_old_ready_selection(workflow):
    w = workflow
    assert w.cli.run(w.args()) == 0
    w.stream_status = "FAIL"
    assert w.cli.run(w.args(["--check-streams", "--check-board"])) == 2
    assert "board" not in w.events
    with pytest.raises(ValueError, match="not prepare"):
        w.cli.run(w.args(record=True))
    assert not w.recordings
    assert not w.camera_open and not w.preview_paused


def test_cancelled_check_invalidates_old_ready_selection(workflow, monkeypatch):
    w = workflow
    assert w.cli.run(w.args()) == 0
    def cancelled(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(w.cli, "board_check", cancelled)
    with pytest.raises(KeyboardInterrupt):
        w.cli.run(w.args(["--check-board"]))
    assert w.report()["status"] == "CANCELLED"
    with pytest.raises(ValueError, match="not prepare"):
        w.cli.run(w.args(record=True))
    assert not w.camera_open and not w.preview_paused


def test_record_refuses_missing_saved_camera_instead_of_substituting(workflow):
    w = workflow
    assert w.cli.run(w.args()) == 0
    w.devices[1]["connected"] = False
    with pytest.raises(ValueError, match="not connected"):
        w.cli.run(w.args(record=True))
    assert not w.events


def test_record_requires_new_preflight_for_legacy_selection(workflow):
    w = workflow
    w.state.mkdir()
    (w.state / "selection.json").write_text(json.dumps({"serials": ["2", "3"]}))
    with pytest.raises(ValueError, match="prepare a reusable"):
        w.cli.run(w.args(record=True))
    assert not w.events


def test_record_resume_validates_dataset_before_opening_hardware(workflow):
    w = workflow
    assert w.cli.run(w.args()) == 0
    with pytest.raises(ValueError, match="does not exist"):
        w.cli.run(w.args(["--resume"], record=True))
    assert not w.events


def test_known_camera_error_blocks_even_when_stability_check_was_skipped(workflow):
    w = workflow
    w.camera_errors["2"] = "Disconnected during board check"
    assert w.cli.run(w.args(["--check-board"])) == 2
    assert not w.report()["ready_for_recording"]
    with pytest.raises(ValueError, match="not prepare"):
        w.cli.run(w.args(record=True))


def test_resume_uses_saved_views_without_repeating_checks(workflow):
    import yaml
    w = workflow
    assert w.cli.run(w.args()) == 0
    root = Path(yaml.safe_load(w.source.read_text())["dataset"]["root"])
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"fps": 15, "features": {
        f"observation.images.{name}": {"shape": [720, 1280, 3], "dtype": "video"}
        for name in ("overhead", "side")}}))
    assert w.cli.run(w.args(["--resume"], record=True)) == 0
    assert w.recordings[-1][1] is True
    assert w.events == ["pause_preview", "record", "restore_preview"]


def test_record_failure_restores_preview(workflow, monkeypatch):
    w = workflow
    assert w.cli.run(w.args()) == 0
    def failed(*args):
        raise RuntimeError("Fake recorder failure")
    monkeypatch.setattr(w.cli, "record", failed)
    with pytest.raises(RuntimeError, match="Fake recorder failure"):
        w.cli.run(w.args(record=True))
    assert w.events[-1] == "restore_preview"
    assert not w.preview_paused


def test_combined_legacy_option_still_closes_cameras_before_recording(workflow):
    w = workflow
    assert w.cli.run(w.args(["--record", "--check-streams", "--check-board"])) == 0
    assert w.events == ["pause_preview", "open_cameras", "stability", "board", "close_cameras",
                        "restore_preview", "pause_preview", "record", "restore_preview"]


@pytest.mark.parametrize('signum', [2, 15])
@pytest.mark.parametrize('child_code', [130, 2])
def test_record_cancellation_forwards_signals_and_preserves_child_failure(monkeypatch, signum, child_code):
    import signal
    from pathlib import Path
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    sent = []
    class Process:
        def wait(self, **kwargs):
            signal.getsignal(signum)(signum, None)
            signal.getsignal(signum)(signum, None)
            return child_code
        def send_signal(self, value):
            sent.append(value)
    monkeypatch.setattr(cli.subprocess, 'Popen', lambda _: Process())
    if child_code == 130:
        with pytest.raises(KeyboardInterrupt):
            cli.record(Path('/fake/record.yaml'), False)
    else:
        assert cli.record(Path('/fake/record.yaml'), False) == child_code
    assert sent == [signal.SIGINT]


@pytest.mark.parametrize("failures", [2, 4])
def test_enumeration_retries_transient_startup_but_reports_persistent_failure(monkeypatch, failures):
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    calls, waits = [], []
    def query():
        calls.append(True)
        if len(calls) <= failures:
            raise RuntimeError("failed to set power state")
        return [SimpleNamespace(get_info=lambda key: {"serial": "123", "name": "D435i"}[key])]
    rs = SimpleNamespace(context=lambda: SimpleNamespace(query_devices=query),
                         camera_info=SimpleNamespace(serial_number="serial", name="name"))
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    if failures == 4:
        with pytest.raises(RuntimeError, match="Camera enumeration failed"):
            cli.query_camera_devices(rs)
        assert len(calls) == 4
    else:
        assert cli.query_camera_devices(rs) == {"123": "D435i"}
        assert len(calls) == 3
    assert len(waits) == len(calls) - 1


def edited_lab_profile(tmp_path):
    """The right-arm GELLO profile, whose leader port is already set."""
    return Path(__file__).resolve().parents[1] / "config/liralab/xarm7_216_gello.yaml"


def test_camera_record_defaults_to_episode_with_saved_selection(workflow, monkeypatch, tmp_path):
    import numpy as np
    from lerobot_robot_ufactory.scripts._uf_lerobot.episode import CAMERA_IDS

    cli = workflow.cli
    preflight_camera = workflow.devices[1]
    external_serial = next(iter(CAMERA_IDS))
    preflight_camera["serial"] = external_serial
    assert cli.run(workflow.args(["--cameras=2"])) == 0

    # Use a real lab controller profile and the saved physical selection.
    profile = edited_lab_profile(tmp_path)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    root = tmp_path / "shared"
    root.mkdir()
    monkeypatch.setenv("UF_COLLECTION_ROOT", str(root))
    archive = {"reference_serial": external_serial, "cameras": {
        external_serial: {"T_reference_from_camera": np.eye(4).tolist(),
                          "factory_intrinsics": {"image_size": [1280, 720]}},
    }}
    monkeypatch.setattr(cli, "run_worker", lambda args, flag: ("mock", archive))

    def recorder(path, resume, *, collection_context):
        assert workflow.preview_paused and not resume and path.is_file()
        context = json.loads(collection_context.read_text())
        assert context["root"] == str(root)
        assert [camera["id"] for camera in context["cameras"]] == ["external_0"]
        workflow.events.append("record")
        return 0

    monkeypatch.setattr(cli, "record", recorder)
    args = cli.parse_args(["--config_path", str(profile), "--state-dir", str(workflow.state)], record_only=True)
    assert args.format == "episode"
    assert cli.run(args) == 0
    assert workflow.events[-2:] == ["record", "restore_preview"]



def test_record_checks_the_collection_folder_before_pausing_preview(workflow, monkeypatch, tmp_path):
    profile = edited_lab_profile(tmp_path)
    assert workflow.cli.run(workflow.args()) == 0
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setenv("UF_COLLECTION_ROOT", str(tmp_path / "missing"))
    args = workflow.cli.parse_args(["--config_path", str(profile), "--state-dir", str(workflow.state)],
                                   record_only=True)
    events_before = list(workflow.events)
    with pytest.raises(ValueError, match="does not exist"):
        workflow.cli.run(args)
    assert workflow.events == events_before  # The camera preview was never paused.


def test_preview_owned_by_another_account_blocks_camera_use():
    calls = []
    def run(command, **kwargs):
        calls.append(command[2])
        return SimpleNamespace(returncode=3)  # This account has no running preview service.
    with pytest.raises(RuntimeError, match="another account"):
        # ...but the shared preview endpoint answers: it is running under someone else.
        with preview_handoff(run, lambda: {"job": {"state": "idle"}, "episode": None}):
            pytest.fail("Must not open cameras the preview still holds")
    assert calls == ["is-active"]


def test_camera_operations_are_exclusive_across_accounts(tmp_path):
    import fcntl

    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    from lerobot_robot_ufactory.utils import system_lock

    # Another account's preflight (its own state folder, its own process) holds the cameras.
    with open(system_lock.lock_path("xarm-cameras"), "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already running"):
            with cli.operation_lock(tmp_path / "bob"):
                pytest.fail("Two camera operations ran at once")
    with cli.operation_lock(tmp_path / "bob"):
        pass  # Free once the other one finished.
    assert system_lock._held == {}



def test_record_reports_an_unedited_gello_port_before_pausing_preview(workflow, monkeypatch):
    profile = Path(__file__).resolve().parents[1] / "config/liralab/xarm7_239_gello.yaml"
    assert workflow.cli.run(workflow.args()) == 0
    args = workflow.cli.parse_args(["--config_path", str(profile), "--state-dir", str(workflow.state)],
                                   record_only=True)
    events_before = list(workflow.events)
    with pytest.raises(ValueError, match="REPLACE_GELLO_239"):
        workflow.cli.run(args)
    assert workflow.events == events_before


def test_printed_record_command_keeps_a_non_default_format(workflow, capsys):
    assert workflow.cli.run(workflow.args()) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if "uf-camera-record" in line)
    assert "--format=lerobot" in line
