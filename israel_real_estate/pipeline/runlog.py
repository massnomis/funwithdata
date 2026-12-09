"""Say why a long-running fetch stopped.

Long fetches run detached and can end without a traceback: a signal, a kill from outside,
or an exception that never reached the terminal. This module makes every exit leave one
line in the log saying which of those happened, with the process's memory and uptime, so
the cause can be read afterwards.

    from . import runlog
    runlog.install("parcels 5000")

SIGKILL cannot be caught by any process. A kill -9 or an out-of-memory kill shows up as
no exit line at all; the supervisor script records that case from the exit status.
"""

from __future__ import annotations

import atexit
import os
import signal
import sys
import time
from datetime import UTC, datetime

_started = time.time()
_name = "?"
_reason = "exited without a recorded reason"


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _rss_mb() -> str:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return f"{int(line.split()[1]) / 1024:.0f} MB"
    except OSError:
        pass
    return "unknown"


def beat(message: str) -> None:
    """A timestamped progress line on stdout."""
    print(f"[{_stamp()}] {message}", flush=True)


def _set_reason(reason: str) -> None:
    global _reason
    _reason = reason


def _on_signal(signum: int, _frame) -> None:
    name = signal.Signals(signum).name
    _set_reason(f"received {name}")
    raise SystemExit(128 + signum)


def _on_exception(exc_type, exc, tb) -> None:
    _set_reason(f"unhandled {exc_type.__name__}: {str(exc)[:200]}")
    sys.__excepthook__(exc_type, exc, tb)


def _at_exit() -> None:
    uptime = time.time() - _started
    beat(
        f"exit [{_name}] pid {os.getpid()} after {uptime / 60:.1f} min, rss {_rss_mb()}: {_reason}"
    )


def done() -> None:
    """Call once the work has completed, just before the process returns."""
    _set_reason("finished normally")


def install(name: str) -> None:
    """Log the start, and route every kind of exit we can catch through one exit line."""
    global _name
    _name = name
    beat(f"start [{name}] pid {os.getpid()}, argv {' '.join(sys.argv)}")
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT):
        signal.signal(sig, _on_signal)
    sys.excepthook = _on_exception
    atexit.register(_at_exit)
