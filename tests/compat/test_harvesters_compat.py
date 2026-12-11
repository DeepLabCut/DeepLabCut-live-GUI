"""Compatibility tests: the installed Harvesters / genicam still match the shim's assumptions.

Run locally:  tox -e harvesters-pinned   (or: pytest -m harvesters_compat tests/compat/test_harvesters_compat.py)
Run in CI:    the harvesters-compat job, against the pinned and the latest Harvesters release.

If these fail after a Harvesters/genicam upgrade, re-verify
dlclivegui/cameras/backends/utils/harvesters_compat.py against the new source (and on hardware:
tests/hardware_e2e), then update the shim, check_api() and TESTED_HARVESTERS_VERSIONS together.
"""

from __future__ import annotations

import importlib.metadata

import pytest

pytestmark = pytest.mark.harvesters_compat

harvesters_core = pytest.importorskip("harvesters.core")
genicam_gentl = pytest.importorskip("genicam.gentl")

from dlclivegui.cameras.backends.utils import harvesters_compat  # noqa: E402


def _versions() -> str:
    return f"harvesters {importlib.metadata.version('harvesters')}, genicam {importlib.metadata.version('genicam')}"


def test_shim_assumptions_hold_for_installed_packages():
    problems = harvesters_compat.check_api(harvesters_core, genicam_gentl)
    assert not problems, f"Harvesters/genicam API changed ({_versions()}):\n- " + "\n- ".join(problems)


def test_installed_harvesters_version_was_verified():
    """Fails on a new major.minor release even if the API checks pass: the shim mirrors private
    behaviour (e.g. the body of ImageAcquirer._fetch) that check_api() can only partly verify."""
    version = importlib.metadata.version("harvesters")
    major_minor = ".".join(version.split(".")[:2])
    assert major_minor in harvesters_compat.TESTED_HARVESTERS_VERSIONS, (
        f"Harvesters {version} has not been verified with harvesters_compat "
        f"(verified: {harvesters_compat.TESTED_HARVESTERS_VERSIONS}). Re-verify, then add it."
    )


def test_shim_uses_installed_genicam_timeout_exception():
    assert harvesters_compat.GenTLTimeoutException is genicam_gentl.TimeoutException


def test_one_shot_poller_matches_real_image_acquirer_members():
    """OneShotPoller.create() must accept an object shaped like the real ImageAcquirer."""
    ia_cls = harvesters_core.ImageAcquirer

    class _Probe:
        _new_buffer_event_monitor_dict = {"stream": type("M", (), {"update_event_data": lambda self, t: None})()}

    for name in ("_finalize_fetching_process", "_update_statistics", "_update_num_images_to_acquire", "try_fetch"):
        setattr(_Probe, name, getattr(ia_cls, name))

    poller = harvesters_compat.make_poller(_Probe())
    assert isinstance(poller, harvesters_compat.OneShotPoller)
