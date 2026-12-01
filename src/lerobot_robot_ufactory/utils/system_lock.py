"""Locks shared by every program and every account on this computer.

Lab members each have their own account, so a lock in a home folder protects nothing.
These locks live in the system temp folder and are released automatically when the
process exits or crashes.
"""

import fcntl
import os
import re
import tempfile
from pathlib import Path

LOCK_DIR = Path(tempfile.gettempdir())


class LockBusy(RuntimeError):
    pass


def acquire_lock(name):
    """Return an open descriptor holding the lock; close it to release. Raises LockBusy."""
    path = LOCK_DIR / f"lerobot-ufactory-{re.sub(r'[^A-Za-z0-9.-]', '_', name)}.lock"
    try:
        while True:
            try:
                fd = os.open(path, os.O_RDONLY)
                break
            except FileNotFoundError:
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
                except FileExistsError:
                    continue  # Another program created it first; open theirs.
                os.fchmod(fd, 0o644)  # Other accounts must be able to open it too.
                break
    except PermissionError as exc:
        raise RuntimeError(f"Cannot open the lock file {path}. Ask an administrator to delete it.") from exc
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise LockBusy(name) from None
    return fd
