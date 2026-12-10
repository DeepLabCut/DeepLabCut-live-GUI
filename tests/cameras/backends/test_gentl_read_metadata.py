"""GenTL read(): camera timestamps and software timestamp timing."""

from __future__ import annotations

import time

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
