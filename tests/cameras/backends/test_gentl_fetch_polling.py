"""GenTL frame fetching: GIL-friendly polling (default) and the blocking fetch() fallback."""

from __future__ import annotations

import time
import types

import pytest

from dlclivegui.cameras.backends.utils import harvesters_compat


@pytest.fixture
def sleeps(monkeypatch, patch_gentl_sdk):
    """Record the backend's poll sleeps instead of sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(patch_gentl_sdk.time, "sleep", lambda s: recorded.append(s))
    return recorded


def _open(gb, gentl_settings_factory, **ns):
    settings = gentl_settings_factory(properties={"gentl": dict(ns)})
    be = gb.GenTLCameraBackend(settings)
    be.open()
    return be, settings


def test_polling_is_default_and_makes_event_waits_non_blocking(patch_gentl_sdk, gentl_settings_factory):
    be, settings = _open(patch_gentl_sdk, gentl_settings_factory)
    try:
        acq = be._acquirer
        assert be._fetch_polling_active is True
        assert acq.timeout_period_on_update_event_data_call == 0

        assert be.read().frame is not None
        # The basic fake has no Harvesters internals, so the public try_fetch() fallback is used.
        assert acq.try_fetch_calls and not acq.fetch_calls
        assert acq.try_fetch_calls[-1] == pytest.approx(harvesters_compat.TRY_FETCH_TIMEOUT_S)
        assert settings.properties["gentl"]["fetch_polling"] is True
        assert settings.properties["gentl"]["fetch_poll_method"] == "try_fetch"
    finally:
        be.close()


def test_polling_sleeps_between_empty_polls(patch_gentl_sdk, gentl_settings_factory, sleeps):
    be, _ = _open(patch_gentl_sdk, gentl_settings_factory, fetch_poll_interval_ms=3)
    try:
        acq = be._acquirer
        acq.empty_polls_before_frame = 2
        acq._empty_polls_left = 2

        assert be.read().frame is not None
        assert len(acq.try_fetch_calls) == 3
        assert sleeps == [pytest.approx(0.003)] * 2
    finally:
        be.close()


@pytest.mark.parametrize("role", ["off", "external"])
def test_polling_raises_timeout_error_after_fetch_timeout(patch_gentl_sdk, gentl_settings_factory, role):
    be, _ = _open(
        patch_gentl_sdk,
        gentl_settings_factory,
        timeout=0.05,
        trigger={"role": role, "timeout": 0.05},
    )
    try:
        be._acquirer.never_deliver = True
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError) as excinfo:
            be.read()
        assert time.perf_counter() - t0 >= 0.05
        assert len(be._acquirer.try_fetch_calls) > 1
        if role == "external":
            assert "hardware trigger" in str(excinfo.value)
    finally:
        be.close()


@pytest.mark.parametrize("value", [0, "0", "off", "blocking"])
def test_polling_disabled_uses_blocking_fetch(patch_gentl_sdk, gentl_settings_factory, value):
    be, settings = _open(patch_gentl_sdk, gentl_settings_factory, fetch_poll_interval_ms=value)
    try:
        acq = be._acquirer
        assert be._fetch_polling_active is False
        assert acq.timeout_period_on_update_event_data_call == 1  # left untouched

        assert be.read().frame is not None
        assert acq.fetch_calls == [pytest.approx(be._timeout)]
        assert not acq.try_fetch_calls
        assert "fetch_polling" not in settings.properties["gentl"]
    finally:
        be.close()


def test_acquirer_without_try_fetch_falls_back_to_blocking_fetch(patch_gentl_sdk, gentl_settings_factory):
    gb = patch_gentl_sdk
    be = gb.GenTLCameraBackend(gentl_settings_factory())

    class BlockingOnly:
        pass

    be._acquirer = BlockingOnly()
    be._configure_fetch_polling()
    assert be._fetch_polling_active is False


def test_genicam_timeout_exception_is_reported_as_timeout_error(patch_gentl_sdk, gentl_settings_factory, monkeypatch):
    """Harvesters raises genicam's TimeoutException, which does not derive from TimeoutError."""
    gb = patch_gentl_sdk

    class GenicamTimeout(Exception):
        pass

    monkeypatch.setattr(gb, "GenTLTimeoutException", GenicamTimeout)
    be, _ = _open(gb, gentl_settings_factory, fetch_poll_interval_ms=0)
    try:

        def _raise(timeout):
            raise GenicamTimeout("no buffer")

        monkeypatch.setattr(be._acquirer, "fetch", _raise)
        with pytest.raises(TimeoutError):
            be.read()
    finally:
        be.close()


@pytest.mark.parametrize(
    "fps, expected_s",
    [
        (None, 0.001),  # unknown frame rate: fallback
        (30.0, 0.002),  # 1/300 s, clamped to max
        (100.0, 0.001),
        (400.0, 0.0005),  # 1/4000 s, clamped to min
    ],
)
def test_auto_poll_interval_tracks_frame_rate(patch_gentl_sdk, gentl_settings_factory, fps, expected_s):
    gb = patch_gentl_sdk
    be = gb.GenTLCameraBackend(gentl_settings_factory())
    be._actual_fps = fps
    assert be._effective_poll_interval_s() == pytest.approx(expected_s)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, None),
        ("auto", None),
        ("", None),
        ("not-a-number", None),
        (0, 0.0),
        ("off", 0.0),
        (-3, 0.0),
        (2, 0.002),
        ("0.5", 0.0005),
    ],
)
def test_parse_poll_interval(patch_gentl_sdk, raw, expected):
    parsed = patch_gentl_sdk.GenTLCameraBackend._parse_poll_interval(raw)
    if expected is None:
        assert parsed is None
    else:
        assert parsed == pytest.approx(expected)


def test_backend_uses_one_shot_poller_when_harvesters_internals_present(
    patch_gentl_sdk, gentl_settings_factory, sleeps
):
    be, settings = _open(patch_gentl_sdk, gentl_settings_factory)
    try:
        inner = be._acquirer

        class Monitor:
            def __init__(self):
                self.calls: list[int] = []
                self.empty_left = 2
                self.buffer = None

            def update_event_data(self, timeout):
                self.calls.append(timeout)
                if self.empty_left:
                    self.empty_left -= 1
                    raise harvesters_compat.GenTLTimeoutException("no buffer")
                self.buffer = types.SimpleNamespace(is_complete=lambda: True, parent=None)

        monitor = Monitor()
        inner._new_buffer_event_monitor_dict = {"stream0": monitor}
        inner._update_num_images_to_acquire = lambda: None
        inner._update_statistics = lambda buffer: None
        inner._finalize_fetching_process = lambda raw_buffer, is_raw: inner._next_buffer()

        be._configure_fetch_polling()
        assert settings.properties["gentl"]["fetch_poll_method"] == "one_shot"

        assert be.read().frame is not None
        assert monitor.calls == [0, 0, 0]  # one zero-wait check per poll
        assert len(sleeps) == 2
        assert not inner.try_fetch_calls
    finally:
        be.close()
