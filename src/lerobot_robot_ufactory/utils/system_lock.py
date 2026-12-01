"""Locks shared by every program and every account on this computer.

Lab members each have their own account, so a lock in a home folder protects nothing.
These locks live in /tmp and are released automatically when the process exits or
crashes. Within one process a lock may be taken again (it is reference counted), so a
command can lock its devices up front and the robot can still lock its arm on connect.
"""

import fcntl
import os
import re
import threading
from pathlib import Path

# Fixed, not tempfile.gettempdir(): a per-account TMPDIR would give each account its own locks.
LOCK_DIR = Path("/tmp")

_held = {}  # name -> [descriptor, count]
_held_guard = threading.Lock()


class LockBusy(RuntimeError):
    pass


def lock_path(name):
    return LOCK_DIR / f"lerobot-ufactory-{re.sub(r'[^A-Za-z0-9.-]', '_', name)}.lock"


def _open(path):
    try:
        while True:
            try:
                return os.open(path, os.O_RDONLY)
            except FileNotFoundError:
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
                except FileExistsError:
                    continue  # Another program created it first; open theirs.
                os.fchmod(fd, 0o644)  # Other accounts must be able to open it too.
                return fd
    except PermissionError as exc:
        raise RuntimeError(f"Cannot open the lock file {path}. Ask an administrator to delete it.") from exc


def acquire_lock(name):
    """Take the named lock, or raise LockBusy if another program holds it. Returns the name."""
    with _held_guard:
        if name in _held:
            _held[name][1] += 1
            return name
        fd = _open(lock_path(name))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise LockBusy(name) from None
        _held[name] = [fd, 1]
        return name


def release_lock(name):
    with _held_guard:
        entry = _held.get(name)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] == 0:
            del _held[name]  # Forget it first: an interruption must never leave a stale entry.
            os.close(entry[0])


def _forget_in_child():
    # A forked helper (e.g. a dataset writer) must not keep the parent's devices locked
    # after the parent exits. Closing the child's copies leaves the parent's locks intact.
    for fd, _ in _held.values():
        try:
            os.close(fd)
        except OSError:
            pass
    _held.clear()


os.register_at_fork(after_in_child=_forget_in_child)
