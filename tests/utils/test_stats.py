from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dlclivegui.utils.stats import RecorderStats, format_dlc_stats, format_recorder_stats

pytestmark = pytest.mark.unit

# -----------------------------
# Exact formatting tests
# -----------------------------


def test_format_recorder_stats_exact():
    stats = RecorderStats(
        frames_written=10,
        frames_enqueued=12,
        write_fps=29.94,
        last_latency=0.01234,
        average_latency=0.05678,
        buffer_seconds=0.4321,
        queue_size=3,
        buffer_size=0,
        dropped_frames=2,
    )

    assert format_recorder_stats(stats) == (
        "10/12 frames | write 29.9 fps | latency 12.3 ms (avg 56.8 ms) | queue 3 (~432 ms) | backlog 2 | dropped 2"
    )


def test_format_dlc_stats_exact_no_profile():
    stats = SimpleNamespace(
        frames_processed=100,
        frames_enqueued=120,
        processing_fps=87.65,  # -> 87.7
        last_latency=0.001,  # 1.0 ms
        average_latency=0.00234,  # 2.3 ms
        queue_size=5,
        frames_dropped=7,
        # Profile fields disabled by avg_inference_time == 0
        avg_inference_time=0.0,
        avg_queue_wait=0.0,
        avg_signal_emit_time=0.0,
        avg_total_process_time=0.0,
        avg_gpu_inference_time=0.0,
        avg_processor_overhead=0.0,
    )

    assert format_dlc_stats(stats) == (
        "100/120 frames | inference 87.7 fps | latency 1.0 ms (avg 2.3 ms) | queue 5 | dropped 7"
    )


def test_format_dlc_stats_exact_with_profile_and_gpu_breakdown():
    stats = SimpleNamespace(
        frames_processed=3,
        frames_enqueued=4,
        processing_fps=12.34,  # -> 12.3
        last_latency=0.01001,  # 10.01 ms -> 10.0
        average_latency=0.02006,  # 20.06 ms -> 20.1
        queue_size=2,
        frames_dropped=1,
        # Profile enabled
        avg_inference_time=0.00555,  # 5.55 ms -> 5.5
        avg_queue_wait=0.00123,  # 1.23 ms -> 1.2
        avg_signal_emit_time=0.00049,  # 0.49 ms -> 0.5
        avg_total_process_time=0.00777,  # 7.77 ms -> 7.8
        # GPU breakdown enabled
        avg_gpu_inference_time=0.0008,  # 0.8 ms
        avg_processor_overhead=0.0002,  # 0.2 ms
    )

    assert format_dlc_stats(stats) == (
        "3/4 frames | "
        "inference 12.3 fps | "
        "latency 10.0 ms (avg 20.1 ms) | "
        "queue 2 | dropped 1"
        "\n[Profile] inf:5.5ms (GPU:0.8ms+proc:0.2ms) "
        "queue:1.2ms signal:0.5ms total:7.8ms"
    )


# -----------------------------
# Strategies (bounded & finite)
# -----------------------------
finite_seconds = st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False)
finite_seconds_small = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
finite_fps = st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False)

nonneg_int = st.integers(min_value=0, max_value=1_000_000)
queue_size_int = st.integers(min_value=0, max_value=10_000)


def _fmt1(x: float) -> str:
    """Exactly the same rounding as f'{x:.1f}'."""
    return f"{x:.1f}"


def _fmt0(x: float) -> str:
    """Exactly the same rounding as f'{x:.0f}'."""
    return f"{x:.0f}"


# -----------------------------
# Recorder stats properties
# -----------------------------
@settings(max_examples=200, deadline=None)
@given(
    frames_written=nonneg_int,
    frames_enqueued=nonneg_int,
    write_fps=finite_fps,
    last_latency=finite_seconds_small,
    average_latency=finite_seconds_small,
    buffer_seconds=finite_seconds,
    queue_size=queue_size_int,
    buffer_size=queue_size_int,
    dropped_frames=nonneg_int,
)
def test_format_recorder_stats_properties(
    frames_written,
    frames_enqueued,
    write_fps,
    last_latency,
    average_latency,
    buffer_seconds,
    queue_size,
    buffer_size,
    dropped_frames,
):
    stats = RecorderStats(
        frames_written=frames_written,
        frames_enqueued=frames_enqueued,
        write_fps=write_fps,
        last_latency=last_latency,
        average_latency=average_latency,
        buffer_seconds=buffer_seconds,
        queue_size=queue_size,
        buffer_size=buffer_size,
        dropped_frames=dropped_frames,
    )

    s = format_recorder_stats(stats)

    assert f"{frames_written}/{frames_enqueued} frames" in s
    assert "write " in s
    assert "latency " in s
    assert "queue " in s
    assert "backlog " in s
    assert f"dropped {dropped_frames}" in s


# -----------------------------
# DLC stats properties
# -----------------------------
def dlc_stats_strategy(profile_enabled: bool):
    """
    Build a strategy for DLC stats where profile block is enabled/disabled.
    - profile enabled iff avg_inference_time > 0
    """
    if profile_enabled:
        avg_inf = st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False)
    else:
        avg_inf = st.floats(min_value=0.0, max_value=0.0, allow_nan=False, allow_infinity=False)

    # For profile enabled case, allow sub-times to be 0..1s
    avg_sub = finite_seconds_small

    return st.fixed_dictionaries(
        {
            "frames_processed": nonneg_int,
            "frames_enqueued": nonneg_int,
            "processing_fps": finite_fps,
            "last_latency": finite_seconds_small,
            "average_latency": finite_seconds_small,
            "queue_size": queue_size_int,
            "frames_dropped": nonneg_int,
            "avg_inference_time": avg_inf,
            "avg_queue_wait": avg_sub,
            "avg_signal_emit_time": avg_sub,
            "avg_total_process_time": avg_sub,
            "avg_gpu_inference_time": avg_sub,
            "avg_processor_overhead": avg_sub,
        }
    ).map(lambda d: SimpleNamespace(**d))


@settings(max_examples=200, deadline=None)
@given(stats=dlc_stats_strategy(profile_enabled=False))
def test_format_dlc_stats_no_profile_properties(stats):
    s = format_dlc_stats(stats)

    # Core structure always present
    assert f"{stats.frames_processed}/{stats.frames_enqueued} frames" in s
    assert f"inference {_fmt1(stats.processing_fps)} fps" in s

    latency_ms = stats.last_latency * 1000.0
    avg_ms = stats.average_latency * 1000.0
    assert f"latency {_fmt1(latency_ms)} ms (avg {_fmt1(avg_ms)} ms)" in s

    assert f"queue {stats.queue_size} | dropped {stats.frames_dropped}" in s

    # Profile must NOT be present
    assert "\n[Profile]" not in s
    assert "GPU:" not in s


@settings(max_examples=250, deadline=None)
@given(stats=dlc_stats_strategy(profile_enabled=True))
def test_format_dlc_stats_profile_properties(stats):
    s = format_dlc_stats(stats)

    # Core structure
    assert f"{stats.frames_processed}/{stats.frames_enqueued} frames" in s
    assert f"inference {_fmt1(stats.processing_fps)} fps" in s

    latency_ms = stats.last_latency * 1000.0
    avg_ms = stats.average_latency * 1000.0
    assert f"latency {_fmt1(latency_ms)} ms (avg {_fmt1(avg_ms)} ms)" in s

    assert f"queue {stats.queue_size} | dropped {stats.frames_dropped}" in s

    # Profile must be present
    assert "\n[Profile]" in s

    inf_ms = stats.avg_inference_time * 1000.0
    queue_ms = stats.avg_queue_wait * 1000.0
    signal_ms = stats.avg_signal_emit_time * 1000.0
    total_ms = stats.avg_total_process_time * 1000.0

    assert f"inf:{_fmt1(inf_ms)}ms" in s
    assert f"queue:{_fmt1(queue_ms)}ms" in s
    assert f"signal:{_fmt1(signal_ms)}ms" in s
    assert f"total:{_fmt1(total_ms)}ms" in s

    # GPU breakdown is conditional:
    gpu_on = (stats.avg_gpu_inference_time > 0) or (stats.avg_processor_overhead > 0)
    if gpu_on:
        gpu_ms = stats.avg_gpu_inference_time * 1000.0
        proc_ms = stats.avg_processor_overhead * 1000.0
        assert f"(GPU:{_fmt1(gpu_ms)}ms+proc:{_fmt1(proc_ms)}ms)" in s
    else:
        assert "GPU:" not in s


def test_format_recorder_stats_exact_with_buffer_capacity():
    stats = RecorderStats(
        frames_written=10,
        frames_enqueued=12,
        write_fps=29.94,
        last_latency=0.01234,
        average_latency=0.05678,
        buffer_seconds=0.4321,
        queue_size=3,
        buffer_size=10,
        dropped_frames=2,
    )

    assert format_recorder_stats(stats) == (
        "10/12 frames | "
        "write 29.9 fps | "
        "latency 12.3 ms (avg 56.8 ms) | "
        "queue 3/10 (30%, ~432 ms) | "
        "backlog 2 | "
        "dropped 2"
    )


# -----------------------------
# RateLimitedLog
# -----------------------------


class _FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _drop_warning(caplog):
    import logging

    from dlclivegui.utils.stats import RateLimitedLog

    logger = logging.getLogger("test.drop_warning")
    caplog.set_level(logging.WARNING, logger=logger.name)
    clock = _FakeClock()
    return (
        RateLimitedLog(
            logger, "queue full for %s", summary=" (%d dropped in the last %.1f s)", interval=1.0, clock=clock
        ),
        clock,
    )


def _messages(caplog):
    return [rec.getMessage() for rec in caplog.records]


def test_drop_warning_logs_first_drop_at_once(caplog):
    warn, _clock = _drop_warning(caplog)

    warn.note("cam0")

    assert _messages(caplog) == ["queue full for cam0"]


def test_drop_warning_summarises_burst_once_per_interval(caplog):
    warn, clock = _drop_warning(caplog)

    warn.note("cam0")  # logged at once
    for _ in range(199):  # 200 fps for one second: counted only
        clock.now += 0.005
        warn.note("cam0")
    assert len(caplog.records) == 1

    clock.now = 101.0  # 1.0 s after the first warning
    warn.note("cam1")

    assert _messages(caplog) == [
        "queue full for cam0",
        "queue full for cam1 (200 dropped in the last 1.0 s)",
    ]


def test_drop_warning_flush_reports_remaining_count(caplog):
    warn, clock = _drop_warning(caplog)

    warn.note("cam0")
    clock.now += 0.2
    warn.note("cam0")
    clock.now += 0.2
    warn.note("cam0")
    warn.flush()

    assert _messages(caplog) == [
        "queue full for cam0",
        "queue full for cam0 (2 dropped in the last 0.4 s)",
    ]


def test_drop_warning_flush_without_drops_logs_nothing_and_restarts(caplog):
    warn, clock = _drop_warning(caplog)

    warn.note("cam0")
    warn.flush()  # nothing counted since the warning
    assert len(caplog.records) == 1

    clock.now += 0.1  # well within the interval, but a new recording: logged at once
    warn.note("cam0")

    assert _messages(caplog) == ["queue full for cam0", "queue full for cam0"]


def test_rate_limited_log_uses_level_and_default_summary(caplog):
    import logging

    from dlclivegui.utils.stats import RateLimitedLog

    logger = logging.getLogger("test.rate_limited_debug")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    clock = _FakeClock()
    log = RateLimitedLog(logger, "waiting on %s", level=logging.DEBUG, interval=2.0, clock=clock)

    log.note("cam0")
    clock.now += 1.0
    log.note("cam0")  # within 2 s: counted
    clock.now += 1.0
    log.note("cam0")

    assert [rec.levelno for rec in caplog.records] == [logging.DEBUG, logging.DEBUG]
    assert _messages(caplog) == ["waiting on cam0", "waiting on cam0 (2 times in the last 2.0 s)"]


def test_rate_limited_log_skips_formatting_when_level_disabled(caplog):
    import logging

    from dlclivegui.utils.stats import RateLimitedLog

    logger = logging.getLogger("test.rate_limited_disabled")
    caplog.set_level(logging.INFO, logger=logger.name)
    log = RateLimitedLog(logger, "waiting on %s", level=logging.DEBUG, clock=_FakeClock())

    log.note("cam0")

    assert caplog.records == []
