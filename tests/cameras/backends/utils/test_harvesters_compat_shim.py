"""Unit tests for the Harvesters compatibility shim, using fakes (no Harvesters needed)."""

from __future__ import annotations

import types

import pytest

from dlclivegui.cameras.backends.utils import harvesters_compat as hc

# ------------------------------------------------------------------ fakes mirroring Harvesters 1.4


class _FakeStream:
    def __init__(self):
        self.requeued = []

    def queue_buffer(self, buffer):
        self.requeued.append(buffer)


class _FakeGenTLBuffer:
    def __init__(self, stream, complete=True):
        self.parent = stream
        self._complete = complete

    def is_complete(self):
        return self._complete


class _FakeMonitor:
    """genicam EventManagerNewBuffer: update_event_data(timeout) then .buffer."""

    def __init__(self, stream):
        self.stream = stream
        self.pending: list[_FakeGenTLBuffer] = []
        self.calls: list[int] = []
        self.buffer = None

    def update_event_data(self, timeout):
        self.calls.append(timeout)
        if not self.pending:
            raise hc.GenTLTimeoutException("no buffer")
        self.buffer = self.pending.pop(0)


class _FakeAcquirer:
    def __init__(self, monitors=1):
        self.stream = _FakeStream()
        self._new_buffer_event_monitor_dict = {f"s{i}": _FakeMonitor(self.stream) for i in range(monitors)}
        self.timeout_period_on_update_event_data_call = 1
        self.log: list = []

    @property
    def monitor(self):
        return next(iter(self._new_buffer_event_monitor_dict.values()))

    def try_fetch(self, *, timeout, is_raw=False):
        self.log.append(("try_fetch", timeout))
        return None

    def _update_num_images_to_acquire(self):
        self.log.append("num_images")

    def _update_statistics(self, buffer):
        self.log.append(("stats", buffer))

    def _finalize_fetching_process(self, raw_buffer, is_raw):
        self.log.append(("finalize", raw_buffer, is_raw))
        return ("wrapped", raw_buffer)


# ------------------------------------------------------------------ pollers


def test_make_poller_prefers_one_shot_when_internals_present():
    assert isinstance(hc.make_poller(_FakeAcquirer()), hc.OneShotPoller)


@pytest.mark.parametrize(
    "breakage",
    ["no_monitor_dict", "two_monitors", "missing_private_method", "monitor_without_update"],
)
def test_make_poller_falls_back_to_try_fetch(breakage):
    acq = _FakeAcquirer(monitors=2 if breakage == "two_monitors" else 1)
    if breakage == "no_monitor_dict":
        del acq._new_buffer_event_monitor_dict
    elif breakage == "missing_private_method":
        acq._update_statistics = None
    elif breakage == "monitor_without_update":
        acq.monitor.update_event_data = None

    poller = hc.make_poller(acq)
    assert isinstance(poller, hc.TryFetchPoller)
    assert poller.poll() is None
    assert acq.log == [("try_fetch", hc.TRY_FETCH_TIMEOUT_S)]


def test_make_poller_returns_none_without_try_fetch():
    acq = types.SimpleNamespace()
    assert hc.make_poller(acq) is None


def test_one_shot_poll_makes_exactly_one_zero_wait_check():
    acq = _FakeAcquirer()
    poller = hc.make_poller(acq)

    assert poller.poll() is None
    assert acq.monitor.calls == [0]
    assert acq.log == []  # nothing finalized, no try_fetch


def test_one_shot_poll_finalizes_complete_buffer_like_harvesters_fetch():
    acq = _FakeAcquirer()
    buf = _FakeGenTLBuffer(acq.stream)
    acq.monitor.pending.append(buf)

    result = hc.make_poller(acq).poll()

    assert result == ("wrapped", buf)
    assert acq.log == ["num_images", ("stats", buf), ("finalize", buf, False)]
    assert acq.stream.requeued == []


def test_one_shot_poll_requeues_incomplete_buffer():
    acq = _FakeAcquirer()
    bad = _FakeGenTLBuffer(acq.stream, complete=False)
    acq.monitor.pending.append(bad)

    assert hc.make_poller(acq).poll() is None
    assert acq.stream.requeued == [bad]
    assert acq.log == []


def test_enable_zero_wait_sets_internal_event_timeout():
    acq = _FakeAcquirer()
    hc.enable_zero_wait(acq)
    assert acq.timeout_period_on_update_event_data_call == 0


# ------------------------------------------------------------------ check_api against fake modules


def _fake_modules():
    """Fake harvesters.core / genicam.gentl modules that satisfy every assumption."""

    class ImageAcquirer:
        def __init__(self):
            self._new_buffer_event_monitor_dict = {}

        @property
        def timeout_period_on_update_event_data_call(self):
            return 1

        @timeout_period_on_update_event_data_call.setter
        def timeout_period_on_update_event_data_call(self, value):
            pass

        def try_fetch(self, *, timeout, is_raw=False):
            pass

        def _fetch(self, monitor):
            monitor.update_event_data(0)
            buffer = monitor.buffer
            buffer.is_complete()
            buffer.parent.queue_buffer(buffer)
            self._update_num_images_to_acquire()
            self._update_statistics(buffer)

        def _finalize_fetching_process(self, raw_buffer, is_raw):
            pass

        def _update_statistics(self, buffer):
            pass

        def _update_num_images_to_acquire(self):
            pass

    class Buffer:
        timestamp = 0
        timestamp_frequency = 0

    class EventManagerNewBuffer:
        buffer = None

        def update_event_data(self, timeout):
            pass

    class GBuffer:
        parent = None

        def is_complete(self):
            pass

    class DataStream:
        def queue_buffer(self, buffer):
            pass

    class TimeoutException(Exception):
        pass

    core = types.SimpleNamespace(ImageAcquirer=ImageAcquirer, Buffer=Buffer)
    gentl = types.SimpleNamespace(
        EventManagerNewBuffer=EventManagerNewBuffer,
        Buffer=GBuffer,
        DataStream=DataStream,
        TimeoutException=TimeoutException,
    )
    return core, gentl


def test_check_api_passes_on_matching_modules():
    core, gentl = _fake_modules()
    assert hc.check_api(core, gentl) == []


def test_check_api_reports_private_signature_change():
    core, gentl = _fake_modules()

    def _finalize_fetching_process(self, buffer, raw, extra):
        pass

    core.ImageAcquirer._finalize_fetching_process = _finalize_fetching_process
    problems = hc.check_api(core, gentl)
    assert any("_finalize_fetching_process" in p for p in problems)


def test_check_api_reports_missing_members():
    core, gentl = _fake_modules()
    del core.ImageAcquirer._update_statistics
    del gentl.DataStream
    problems = hc.check_api(core, gentl)
    assert any("_update_statistics" in p for p in problems)
    assert any("queue_buffer" in p for p in problems)


def test_check_api_reports_changed_fetch_loop():
    core, gentl = _fake_modules()

    def _fetch(self, monitor):
        return monitor.next_buffer()

    core.ImageAcquirer._fetch = _fetch
    problems = hc.check_api(core, gentl)
    assert any("_fetch()" in p and "update_event_data" in p for p in problems)
