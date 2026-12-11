# dlclivegui/utils/stats.py
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dlclivegui.services.dlc_processor import ProcessorStats


@dataclass
class RecorderStats:
    """Snapshot of recorder throughput metrics."""

    frames_enqueued: int = 0
    frames_written: int = 0
    dropped_frames: int = 0
    queue_size: int = 0
    buffer_size: int = 0
    average_latency: float = 0.0
    last_latency: float = 0.0
    write_fps: float = 0.0
    buffer_seconds: float = 0.0

    @property
    def backlog_frames(self) -> int:
        """Frames accepted by recorder but not yet written."""
        return max(0, self.frames_enqueued - self.frames_written)

    @property
    def queue_fill_ratio(self) -> float:
        """Queue fill ratio in [0, 1], or 0 when capacity is unknown."""
        if self.buffer_size <= 0:
            return 0.0
        return min(1.0, max(0.0, self.queue_size / self.buffer_size))


class WorkerTimingStats:
    """Tiny timing accumulator for camera worker performance diagnostics.

    Usage:
        with stats.measure("read"):
            frame, ts = backend.read()

    Logs aggregate timings once per log_interval seconds.
    """

    def __init__(
        self, camera_id: str, *, logger: logging.Logger | None = None, log_interval: float = 1.0, enabled: bool = True
    ):
        self.camera_id = camera_id
        self.log_interval = float(log_interval)
        self.enabled = bool(enabled)
        self.logger = logger or logging.getLogger(__name__)
        if self.enabled:  # force logger to proper level
            if not self.logger.isEnabledFor(logging.DEBUG):
                self.logger.setLevel(logging.DEBUG)

        self._last_log = time.perf_counter()
        self._frames = 0
        self._timeouts = 0
        self._errors = 0
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    class _Measure:
        def __init__(self, parent: WorkerTimingStats, name: str):
            self.parent = parent
            self.name = name
            self.t0 = 0.0
            self.elapsed = 0.0

        def __enter__(self):
            if self.parent.enabled:
                self.t0 = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb):
            if not self.parent.enabled:
                return False

            self.elapsed = time.perf_counter() - self.t0
            self.parent._totals[self.name] = self.parent._totals.get(self.name, 0.0) + self.elapsed
            self.parent._counts[self.name] = self.parent._counts.get(self.name, 0) + 1
            return False

    def measure(self, name: str):
        return self._Measure(self, name)

    def note_frame(self) -> None:
        if self.enabled:
            self._frames += 1

    def note_timeout(self) -> None:
        if self.enabled:
            self._timeouts += 1

    def note_error(self) -> None:
        if self.enabled:
            self._errors += 1

    def maybe_log(self) -> None:
        if not self.enabled:
            return

        now = time.perf_counter()
        elapsed = now - self._last_log
        if elapsed < self.log_interval:
            return

        fps = self._frames / max(elapsed, 1e-9)

        parts = [
            f"[Worker {self.camera_id}]",
            f"fps={fps:.1f}",
            f"frames={self._frames}",
        ]

        if self._timeouts:
            parts.append(f"timeouts={self._timeouts}")
        if self._errors:
            parts.append(f"errors={self._errors}")

        for name in sorted(self._totals):
            count = max(self._counts.get(name, 0), 1)
            avg_ms = 1000.0 * self._totals[name] / count
            parts.append(f"avg_{name}_ms={avg_ms:.3f}")

        self.logger.debug(" ".join(parts))

        self._last_log = now
        self._frames = 0
        self._timeouts = 0
        self._errors = 0
        self._totals.clear()
        self._counts.clear()


class RateLimitedLog:
    """Log a repeating event at most once per interval, with how often it happened.

    The first event is logged at once. Events within the next ``interval`` seconds are only
    counted; the next event after that logs the count since the previous message. Call
    flush() when the producer stops, so that events at the very end are reported too.

    ``message`` is a %-format string for the details of the latest event (its ``args`` in
    note()). ``summary`` is appended when events were counted; it takes the count and the time
    span in seconds. Safe to call from several threads.
    """

    def __init__(
        self,
        logger: logging.Logger,
        message: str,
        *,
        summary: str = " (%d times in the last %.1f s)",
        level: int = logging.WARNING,
        interval: float = 1.0,
        clock=time.monotonic,
    ):
        self._logger = logger
        self._message = message
        self._summary = summary
        self._level = level
        self._interval = float(interval)
        self._clock = clock
        self._lock = threading.Lock()
        self._count = 0
        self._window_start: float | None = None
        self._last_args: tuple = ()

    def note(self, *args) -> None:
        """Count one event; ``args`` fill ``message`` if a message is logged now."""
        now = self._clock()
        with self._lock:
            self._count += 1
            self._last_args = args
            if self._window_start is not None and now - self._window_start < self._interval:
                return
            count, span = self._take_locked(now)
        self._log(count, span, args)

    def flush(self) -> None:
        """Log events counted since the last message, if any, and start over: the next event
        (e.g. in the next recording) is logged at once again."""
        now = self._clock()
        with self._lock:
            count, span = self._take_locked(now) if self._count else (0, 0.0)
            args = self._last_args
            self._window_start = None
        if count:
            self._log(count, span, args)

    def _take_locked(self, now: float) -> tuple[int, float]:
        count = self._count
        span = 0.0 if self._window_start is None else now - self._window_start
        self._count = 0
        self._window_start = now
        return count, span

    def _log(self, count: int, span: float, args: tuple) -> None:
        if not self._logger.isEnabledFor(self._level):
            return
        if span > 0.0:
            self._logger.log(self._level, self._message + self._summary, *args, count, span)
        else:
            self._logger.log(self._level, self._message, *args)


def format_recorder_stats(stats: RecorderStats) -> str:
    latency_ms = stats.last_latency * 1000.0
    avg_ms = stats.average_latency * 1000.0
    buffer_ms = stats.buffer_seconds * 1000.0

    if stats.buffer_size > 0:
        fill_pct = stats.queue_fill_ratio * 100.0
        queue_text = f"{stats.queue_size}/{stats.buffer_size} ({fill_pct:.0f}%, ~{buffer_ms:.0f} ms)"
    else:
        queue_text = f"{stats.queue_size} (~{buffer_ms:.0f} ms)"

    return (
        f"{stats.frames_written}/{stats.frames_enqueued} frames | "
        f"write {stats.write_fps:.1f} fps | "
        f"latency {latency_ms:.1f} ms (avg {avg_ms:.1f} ms) | "
        f"queue {queue_text} | "
        f"backlog {stats.backlog_frames} | "
        f"dropped {stats.dropped_frames}"
    )


def format_dlc_stats(stats: ProcessorStats) -> str:
    latency_ms = stats.last_latency * 1000.0
    avg_ms = stats.average_latency * 1000.0
    profile = ""
    if stats.avg_inference_time > 0:
        inf_ms = stats.avg_inference_time * 1000.0
        queue_ms = stats.avg_queue_wait * 1000.0
        signal_ms = stats.avg_signal_emit_time * 1000.0
        total_ms = stats.avg_total_process_time * 1000.0
        gpu_breakdown = ""
        if stats.avg_gpu_inference_time > 0 or stats.avg_processor_overhead > 0:
            gpu_ms = stats.avg_gpu_inference_time * 1000.0
            proc_ms = stats.avg_processor_overhead * 1000.0
            gpu_breakdown = f" (GPU:{gpu_ms:.1f}ms+proc:{proc_ms:.1f}ms)"
        profile = (
            f"\n[Profile] inf:{inf_ms:.1f}ms{gpu_breakdown} "
            f"queue:{queue_ms:.1f}ms signal:{signal_ms:.1f}ms total:{total_ms:.1f}ms"
        )

    return (
        f"{stats.frames_processed}/{stats.frames_enqueued} frames | "
        f"inference {stats.processing_fps:.1f} fps | "
        f"latency {latency_ms:.1f} ms (avg {avg_ms:.1f} ms) | "
        f"queue {stats.queue_size} | dropped {stats.frames_dropped}{profile}"
    )
