"""Ctrl+C, kill, and a closed terminal or dropped ssh session must all run the cleanup that stops the arm."""

import os
import runpy
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

CHILD = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from lerobot_robot_ufactory.scripts import uf_lerobot_record, uf_robot_teleop
    ready, marker, program = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

    def session(*args, **kwargs):
        try:
            ready.touch()
            while True:
                time.sleep(0.05)
        finally:
            print("cleanup output after the terminal closed must not break cleanup")
            marker.write_text("cleanup ran")

    if program == "record":
        uf_lerobot_record._run_record_command = session
        sys.exit(uf_lerobot_record.main())
    sys.argv = ["uf-robot-teleop"]
    uf_robot_teleop.get_cfg = lambda: None
    uf_robot_teleop.validate_gello_config = lambda cfg: None
    uf_robot_teleop.confirm_gello_start = lambda cfg: None
    uf_robot_teleop.teleop_loop = session
    sys.exit(uf_robot_teleop.main())
""")


@pytest.mark.parametrize("program", ["record", "teleop"])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP], ids=lambda s: s.name)
def test_stop_signal_runs_arm_cleanup(tmp_path, program, sig):
    ready, marker = tmp_path / "ready", tmp_path / "marker"
    child = subprocess.Popen([sys.executable, "-c", CHILD, str(ready), str(marker), program],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 120
        while not ready.exists():
            assert child.poll() is None, child.stderr.read().decode()
            assert time.monotonic() < deadline
            time.sleep(0.05)
        child.send_signal(sig)
        assert child.wait(timeout=30) == 130
    finally:
        if child.poll() is None:
            child.kill()
    assert marker.exists(), f"{program} exited on {sig.name} without its cleanup"


def test_camera_helper_loads_without_this_package(monkeypatch):
    # The calibration helper runs this file under the camera project's own Python.
    script = Path(__file__).parents[1] / "src/lerobot_robot_ufactory/scripts/uf_camera_preflight.py"
    for name in list(sys.modules):
        if name == "lerobot_robot_ufactory" or name.startswith("lerobot_robot_ufactory."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "lerobot_robot_ufactory", None)  # Makes any import fail.
    namespace = runpy.run_path(str(script), run_name="camera_helper")
    assert callable(namespace["worker"])


WRAPPER = textwrap.dedent("""
    import subprocess, sys
    from pathlib import Path
    from types import SimpleNamespace
    from lerobot_robot_ufactory.scripts import uf_camera_preflight as cli
    from lerobot_robot_ufactory.utils import camera_preflight as checks
    log = open(sys.argv[1], "a", buffering=1)

    def systemctl(command, **kwargs):
        log.write(command[2] + "\\n")
        return SimpleNamespace(returncode=0)

    real_popen = subprocess.Popen
    cli.subprocess.Popen = lambda command: real_popen(["sleep", "30"])  # Stands in for the recorder.

    def run(args):
        with checks.preview_handoff(systemctl, lambda: {"job": {"state": "idle"}, "episode": None}):
            log.write("recording\\n")
            return cli.record(Path("/fake/record.yaml"), False)

    cli.run = run
    sys.argv = ["uf-camera-record", "--config_path", "/fake/source.yaml"]
    sys.exit(cli.main(record_only=True))
""")


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP], ids=lambda s: s.name)
def test_camera_record_wrapper_restores_preview_on_stop_signal(tmp_path, sig):
    log = tmp_path / "log"
    log.touch()
    process = subprocess.Popen([sys.executable, "-c", WRAPPER, str(log)], start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 60
        while "recording" not in log.read_text():
            assert process.poll() is None, process.stderr.read().decode()
            assert time.monotonic() < deadline
            time.sleep(.05)
        time.sleep(.3)
        process.send_signal(sig)
        assert process.wait(timeout=30) == 130
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert log.read_text().split()[-1] == "start", "camera preview was paused and never restored"
