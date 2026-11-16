"""Offline camera preflight tests: fake cameras, no robot connections."""

import copy
import json
import subprocess
from types import SimpleNamespace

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
    with preview_handoff(run):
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


@pytest.mark.parametrize('accepted', [False, True])
def test_record_handoff_requires_explicit_acceptance_and_closes_cameras(tmp_path, monkeypatch, accepted):
    import yaml
    from contextlib import contextmanager
    from lerobot_robot_ufactory.utils import camera_preflight as checks
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    source = tmp_path/'source.yaml'
    original = config()
    original['dataset']['root'] = str(tmp_path/'new-dataset')
    source.write_text(yaml.safe_dump(original))
    calls = []
    class FakeSession:
        errors = {}
        def __init__(self, specs, **kwargs):
            pass
        def __enter__(self):
            return self
        def measure(self, *args):
            return {c['serial']: {'status': 'PASS', 'effective_fps': c['fps'],
                    'target_fps': c['fps'], 'timeouts': 0, 'max_no_new_frame_ms': 70.} for c in specs()[1:]}
        def __exit__(self, *args):
            calls.append('cameras_closed')
    @contextmanager
    def handoff():
        calls.append('preview_paused')
        try:
            yield
        finally:
            calls.append('preview_restored')
    def recorder(path, resume):
        assert calls[-1] == 'cameras_closed'
        assert set(yaml.safe_load(path.read_text())['robot']['cameras']) == {'overhead', 'side'}
        calls.append('record')
        return 0
    monkeypatch.setattr(checks, 'CameraSession', FakeSession)
    monkeypatch.setattr(checks, 'preview_handoff', handoff)
    monkeypatch.setattr(cli, 'configure_sdk', lambda args: None)
    monkeypatch.setattr(cli, 'inventory', lambda args: specs())
    monkeypatch.setattr(cli, 'board_check', lambda *args: {'status': 'UNKNOWN', 'message': 'No visible board.'})
    monkeypatch.setattr(cli, 'record', recorder)
    monkeypatch.setattr('sys.stdin', SimpleNamespace(isatty=lambda: False))
    args = SimpleNamespace(list=False, config_path=source, state_dir=tmp_path/'state', cameras='2,3',
        dataset_root=None, repo_id=None, record=True, resume=False, skip_board=True,
        seconds=1, no_preview=True, allow_unverified_calibration=accepted)
    assert cli.run(args) == (0 if accepted else 1)
    assert ('record' in calls) is accepted
    assert calls[-1] == 'preview_restored'
    report = json.loads(next((tmp_path/'state/runs').glob('*/report.json')).read_text())
    assert report['recorder_started'] is accepted
    assert report['unverified_calibration_accepted'] is accepted


@pytest.mark.parametrize('signum', [2, 15])
def test_record_cancellation_does_not_send_duplicate_terminal_interrupt(monkeypatch, signum):
    import signal
    from pathlib import Path
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    sent = []
    class Process:
        def wait(self, **kwargs):
            signal.getsignal(signum)(signum, None)
            return 130
        def send_signal(self, value):
            sent.append(value)
    monkeypatch.setattr(cli.subprocess, 'Popen', lambda _: Process())
    with pytest.raises(KeyboardInterrupt):
        cli.record(Path('/fake/record.yaml'), False)
    assert sent == ([] if signum == signal.SIGINT else [signal.SIGINT])
