"""Compatibility shim for Harvesters / genicam behaviour the GenTL backend relies on.

All uses of private or undocumented Harvesters behaviour live here. The assumptions are
checked against the installed packages by ``check_api()`` and
``tests/compat/test_harvesters_compat.py``; update both together.

Assumptions (verified with Harvesters 1.4.3, genicam 1.5.1):

1. ``ImageAcquirer.timeout_period_on_update_event_data_call = 0`` (public property, ms) makes
   each GenTL event wait return immediately. The behaviour of 0 is not documented.
2. ``ImageAcquirer._new_buffer_event_monitor_dict`` (private) holds one genicam
   ``EventManagerNewBuffer`` per stream. One-shot polling mirrors a single iteration of
   ``ImageAcquirer._fetch()``: ``monitor.update_event_data(0)``; if ``buffer.is_complete()``:
   ``_update_num_images_to_acquire()``, ``_update_statistics(buffer)``,
   ``_finalize_fetching_process(buffer, False)``; otherwise
   ``buffer.parent.queue_buffer(buffer)``.
3. Harvesters raises ``genicam.gentl.TimeoutException`` on fetch timeouts; it does not derive
   from ``TimeoutError``.

``try_fetch()`` measures timeout with ``time.time()``.
Each empty ``try_fetch()`` holds the GIL until the wall clock ticks.
genicam's bindings never release the GIL, so it starves every other Python thread.
Note that moving all camera backend reads into a subprocess could be the cleaner long-term solution,
but it would require a larger refactor and careful testing with every backend.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

LOG = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency
    from genicam.gentl import TimeoutException as GenTLTimeoutException  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    GenTLTimeoutException = TimeoutError  # type: ignore

# Harvesters versions (major.minor) whose internals this shim was checked against.
TESTED_HARVESTERS_VERSIONS: tuple[str, ...] = ("1.4",)

# try_fetch() fallback timeout; see the module docstring for why it can still spin ~1 ms.
TRY_FETCH_TIMEOUT_S: float = 1e-4

_REQUIRED_ACQUIRER_PRIVATE = ("_finalize_fetching_process", "_update_statistics", "_update_num_images_to_acquire")


def enable_zero_wait(acquirer) -> None:
    """Make each GenTL event wait return immediately (assumption 1). Raises on failure."""
    acquirer.timeout_period_on_update_event_data_call = 0  # ms


class TryFetchPoller:
    """Fallback: public ``try_fetch()`` with a tiny timeout (may spin until time.time() ticks)."""

    method = "try_fetch"

    def __init__(self, acquirer):
        self._acquirer = acquirer

    def poll(self):
        return self._acquirer.try_fetch(timeout=TRY_FETCH_TIMEOUT_S)


class OneShotPoller:
    """One non-blocking check for a complete buffer per ``poll()``."""

    method = "one_shot"

    def __init__(self, acquirer, monitor):
        self._acquirer = acquirer
        self._monitor = monitor

    @classmethod
    def create(cls, acquirer) -> OneShotPoller | None:
        """Return a poller if the acquirer exposes the private members needed, else None."""
        monitors = getattr(acquirer, "_new_buffer_event_monitor_dict", None)
        if not isinstance(monitors, dict) or len(monitors) != 1:
            return None
        if not all(callable(getattr(acquirer, name, None)) for name in _REQUIRED_ACQUIRER_PRIVATE):
            return None
        monitor = next(iter(monitors.values()))
        if not callable(getattr(monitor, "update_event_data", None)):
            return None
        return cls(acquirer, monitor)

    def poll(self):
        try:
            self._monitor.update_event_data(0)
        except GenTLTimeoutException:
            return None
        buffer = self._monitor.buffer
        try:
            complete = bool(buffer.is_complete())
        except Exception:
            complete = False
        if not complete:
            LOG.debug("GenTL buffer incomplete or not available; discarded.")
            buffer.parent.queue_buffer(buffer)
            return None
        self._acquirer._update_num_images_to_acquire()
        self._acquirer._update_statistics(buffer)
        return self._acquirer._finalize_fetching_process(buffer, False)


def make_poller(acquirer) -> OneShotPoller | TryFetchPoller | None:
    """Best available non-blocking poller for ``acquirer``, or None if it cannot poll."""
    poller = OneShotPoller.create(acquirer)
    if poller is not None:
        return poller
    if callable(getattr(acquirer, "try_fetch", None)):
        return TryFetchPoller(acquirer)
    return None


# ---------------------------------------------------------------------------
# API checks (used by tests/compat/test_harvesters_compat.py)
# ---------------------------------------------------------------------------


def _param_names(func) -> list[str]:
    try:
        return list(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        return []


def _source(func) -> str:
    try:
        return inspect.getsource(func)
    except (OSError, TypeError):
        return ""


def check_api(core: Any = None, gentl: Any = None) -> list[str]:
    """Return a list of broken assumptions against the given (default: installed) modules."""
    if core is None:
        import harvesters.core as core  # type: ignore
    if gentl is None:
        import genicam.gentl as gentl  # type: ignore

    problems: list[str] = []
    ia = getattr(core, "ImageAcquirer", None)
    if ia is None:
        return ["harvesters.core.ImageAcquirer is missing"]

    # 1. Public property with a setter.
    prop = getattr(ia, "timeout_period_on_update_event_data_call", None)
    if not isinstance(prop, property) or prop.fset is None:
        problems.append("ImageAcquirer.timeout_period_on_update_event_data_call is not a settable property")

    # Public fallback.
    if "timeout" not in _param_names(getattr(ia, "try_fetch", None)):
        problems.append("ImageAcquirer.try_fetch(timeout=...) is missing")

    # 2. Private members and the _fetch() iteration mirrored by OneShotPoller.
    for name in _REQUIRED_ACQUIRER_PRIVATE:
        if not callable(getattr(ia, name, None)):
            problems.append(f"ImageAcquirer.{name} is missing")
    if _param_names(getattr(ia, "_finalize_fetching_process", None))[1:] != ["raw_buffer", "is_raw"]:
        problems.append("ImageAcquirer._finalize_fetching_process(raw_buffer, is_raw) signature changed")
    if _param_names(getattr(ia, "_update_statistics", None))[1:] != ["buffer"]:
        problems.append("ImageAcquirer._update_statistics(buffer) signature changed")
    if "_new_buffer_event_monitor_dict" not in _source(ia.__init__):
        problems.append("ImageAcquirer no longer sets _new_buffer_event_monitor_dict")
    fetch_src = _source(getattr(ia, "_fetch", None))
    for fragment in (
        "update_event_data",
        "is_complete",
        "queue_buffer",
        "_update_num_images_to_acquire",
        "_update_statistics",
    ):
        if fragment not in fetch_src:
            problems.append(f"ImageAcquirer._fetch() no longer uses {fragment!r}")

    # genicam objects used by OneShotPoller.
    manager = getattr(gentl, "EventManagerNewBuffer", None)
    if manager is None or not callable(getattr(manager, "update_event_data", None)):
        problems.append("genicam.gentl.EventManagerNewBuffer.update_event_data is missing")
    elif not hasattr(manager, "buffer"):
        problems.append("genicam.gentl.EventManagerNewBuffer.buffer is missing")
    buffer_cls = getattr(gentl, "Buffer", None)
    if (
        buffer_cls is None
        or not callable(getattr(buffer_cls, "is_complete", None))
        or not hasattr(buffer_cls, "parent")
    ):
        problems.append("genicam.gentl.Buffer.is_complete / .parent is missing")
    if not callable(getattr(getattr(gentl, "DataStream", None), "queue_buffer", None)):
        problems.append("genicam.gentl.DataStream.queue_buffer is missing")

    # 3. Timeout exception.
    if not isinstance(getattr(gentl, "TimeoutException", None), type):
        problems.append("genicam.gentl.TimeoutException is missing")

    # Buffer timestamps used for camera-clock metadata (public).
    hbuffer = getattr(core, "Buffer", None)
    for name in ("timestamp", "timestamp_frequency"):
        if not hasattr(hbuffer, name):
            problems.append(f"harvesters.core.Buffer.{name} is missing")

    return problems
