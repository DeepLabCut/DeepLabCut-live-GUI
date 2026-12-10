"""GenTL read(): camera timestamps, software timestamp timing, bounded exposure/gain readback."""

from __future__ import annotations

import time
from collections import Counter

import pytest


def _open(gb, gentl_settings_factory, **ns):
    settings = gentl_settings_factory(properties={"gentl": dict(ns)})
    be = gb.GenTLCameraBackend(settings)
    be.open()
    return be


# ------------------------------------------------------------------ camera timestamps


def test_capabilities_advertise_hardware_frame_timestamps(patch_gentl_sdk):
    caps = patch_gentl_sdk.GenTLCameraBackend.static_capabilities()
    assert caps["hardware_frame_timestamps"] == patch_gentl_sdk.SupportLevel.BEST_EFFORT


def test_buffer_timestamps_become_camera_clock_metadata(patch_gentl_sdk, gentl_settings_factory):
    be = _open(patch_gentl_sdk, gentl_settings_factory)
    try:
        acq = be._acquirer
        acq.buffer_timestamps = True
        acq.timestamp_step = 5_000_000  # 5 ms per frame at 1 GHz

        metas = [be.read().timestamp_metadata for _ in range(3)]

        assert all(m is not None for m in metas)
        assert metas[0].kind == "camera_clock"
        assert metas[0].backend == "gentl"
        assert metas[0].default_reported == "seconds"
        assert metas[0].tick_frequency_hz == pytest.approx(1e9)
        assert metas[1].seconds - metas[0].seconds == pytest.approx(0.005)
        assert metas[2].raw_value - metas[1].raw_value == 5_000_000
        assert metas[0].extra == {"fetch_polling": True}
    finally:
        be.close()


def test_unknown_tick_frequency_reports_raw_ticks(patch_gentl_sdk, gentl_settings_factory):
    be = _open(patch_gentl_sdk, gentl_settings_factory)
    try:
        be._acquirer.buffer_timestamps = True
        be._acquirer.timestamp_frequency = 0

        meta = be.read().timestamp_metadata

        assert meta.seconds is None
        assert meta.default_reported == "raw_value"
        assert meta.raw_value > 0
    finally:
        be.close()


def test_missing_buffer_timestamps_are_given_up_after_limit(patch_gentl_sdk, gentl_settings_factory):
    gb = patch_gentl_sdk
    be = _open(gb, gentl_settings_factory)
    try:
        for _ in range(gb.GenTLCameraBackend._TIMESTAMP_MISSING_LIMIT):
            assert be.read().timestamp_metadata is None
        assert be._ts_unavailable is True

        # Once given up, later buffers are not asked for a timestamp at all.
        be._acquirer.buffer_timestamps = True
        assert be.read().timestamp_metadata is None
    finally:
        be.close()


def test_software_timestamp_is_taken_before_conversion(patch_gentl_sdk, gentl_settings_factory, monkeypatch):
    be = _open(patch_gentl_sdk, gentl_settings_factory)
    try:
        convert_started: list[float] = []
        original = be._convert_frame

        def slow_convert(frame):
            convert_started.append(time.time())
            time.sleep(0.02)
            return original(frame)

        monkeypatch.setattr(be, "_convert_frame", slow_convert)
        captured = be.read()

        assert captured.software_timestamp <= convert_started[0]
    finally:
        be.close()


# ------------------------------------------------------------------ exposure/gain readback


class _CountingNodeMap:
    """Wraps a node map, counts attribute lookups, and hides some nodes."""

    def __init__(self, inner, hidden: set[str]):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_hidden", hidden)
        object.__setattr__(self, "counts", Counter())

    def __getattr__(self, name):
        self.counts[name] += 1
        if name in self._hidden:
            raise AttributeError(name)
        return getattr(self._inner, name)


_EXPOSURE_GAIN_NODES = {"ExposureTime", "ExposureTimeAbs", "Exposure", "Gain", "GainRaw"}


@pytest.fixture
def clock(monkeypatch, patch_gentl_sdk):
    """Controllable perf_counter for the backend module."""
    now = [1000.0]
    monkeypatch.setattr(patch_gentl_sdk.time, "perf_counter", lambda: now[0])
    return now


def test_missing_exposure_gain_nodes_are_retried_boundedly(patch_gentl_sdk, gentl_settings_factory, clock):
    gb = patch_gentl_sdk
    be = _open(gb, gentl_settings_factory)
    try:
        node_map = _CountingNodeMap(be._acquirer.remote_device.node_map, hidden=_EXPOSURE_GAIN_NODES)
        be._acquirer.remote_device.node_map = node_map
        be._actual_exposure = None
        be._actual_gain = None
        be._exposure_gain_retries_left = gb.GenTLCameraBackend._EXPOSURE_GAIN_RETRIES

        # Many frames within one retry interval: one readback attempt.
        for _ in range(50):
            be.read()
        assert sum(node_map.counts[n] for n in _EXPOSURE_GAIN_NODES) == len(_EXPOSURE_GAIN_NODES)

        # Advancing past the interval repeatedly: capped at _EXPOSURE_GAIN_RETRIES attempts in total.
        for _ in range(20):
            clock[0] += gb.GenTLCameraBackend._EXPOSURE_GAIN_RETRY_INTERVAL_S + 0.01
            be.read()
        attempts = gb.GenTLCameraBackend._EXPOSURE_GAIN_RETRIES
        assert sum(node_map.counts[n] for n in _EXPOSURE_GAIN_NODES) == attempts * len(_EXPOSURE_GAIN_NODES)

        # No full telemetry re-read per frame.
        assert node_map.counts["DeviceLinkThroughputLimit"] == 0
    finally:
        be.close()


def test_exposure_gain_readback_stops_once_found(patch_gentl_sdk, gentl_settings_factory, clock):
    be = _open(patch_gentl_sdk, gentl_settings_factory)
    try:
        node_map = _CountingNodeMap(be._acquirer.remote_device.node_map, hidden=set())
        be._acquirer.remote_device.node_map = node_map
        be._actual_exposure = None
        be._actual_gain = None

        be.read()
        first = sum(node_map.counts.values())
        assert be._actual_exposure is not None and be._actual_gain is not None

        for _ in range(5):
            clock[0] += 2.0
            be.read()
        assert sum(node_map.counts.values()) == first
        assert be.settings.properties["gentl"]["actual_exposure"] == pytest.approx(be._actual_exposure)
    finally:
        be.close()
