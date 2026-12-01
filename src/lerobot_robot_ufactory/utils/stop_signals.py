"""Make Ctrl+C, `kill` and a closed terminal or dropped ssh session all stop the arm.

By default a closed terminal (SIGHUP) or `kill` (SIGTERM) ends Python without running
any cleanup, leaving the arm enabled with its last target. Inside `stop_on_signals()`
each of them raises KeyboardInterrupt once, so the normal cleanup path runs.
"""

import os
import signal
from contextlib import contextmanager

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def detach_from_terminal():
    """After a hangup, send output to /dev/null so cleanup cannot fail writing to a closed terminal."""
    devnull = os.open(os.devnull, os.O_RDWR)
    try:
        for fd in (0, 1, 2):
            os.dup2(devnull, fd)
    finally:
        os.close(devnull)


@contextmanager
def stop_on_signals():
    interrupted = False

    def handler(signum, _frame):
        nonlocal interrupted
        if signum == signal.SIGHUP:
            detach_from_terminal()
        # Only the first signal interrupts; later ones must not cut cleanup short.
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt

    previous = {sig: signal.getsignal(sig) for sig in STOP_SIGNALS}
    try:
        for sig in STOP_SIGNALS:
            signal.signal(sig, handler)
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
