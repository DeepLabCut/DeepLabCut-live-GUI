# dlclivegui/cameras/base.py
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ..config import CameraSettings

if TYPE_CHECKING:
    from ..utils.timestamps import FrameTimestampMetadata
    from .factory import DetectedCamera

_BACKEND_REGISTRY: dict[str, type[CameraBackend]] = {}

logger = logging.getLogger(__name__)


def register_backend(name: str):
    """
    Decorator to register a camera backend class.

    Usage:
        @register_backend("opencv")
        class OpenCVCameraBackend(CameraBackend):
            ...
    """

    def decorator(cls: type[CameraBackend]):
        if not issubclass(cls, CameraBackend):
            raise TypeError(f"Backend '{name}' must subclass CameraBackend")
        _BACKEND_REGISTRY[name.lower()] = cls
        logger.debug(f"Registered camera backend '{name}' -> {cls}")
        return cls

    return decorator


def register_backend_direct(name: str, cls: type[CameraBackend]):
    """Allow tests or dynamic plugins to register backends programmatically."""
    if not issubclass(cls, CameraBackend):
        raise TypeError(f"Backend '{name}' must subclass CameraBackend")
    _BACKEND_REGISTRY[name.lower()] = cls


def unregister_backend(name: str):
    """Remove a backend from the registry. Useful for tests."""
    _BACKEND_REGISTRY.pop(name.lower(), None)


def reset_backends():
    """Clear registry (useful for isolated unit tests)."""
    _BACKEND_REGISTRY.clear()


class SupportLevel(str, Enum):
    """Allows definition of backend capabilities for UI"""

    UNSUPPORTED = "unsupported"
    BEST_EFFORT = "best_effort"
    SUPPORTED = "supported"


DEFAULT_CAPABILITIES: dict[str, SupportLevel] = {
    "set_resolution": SupportLevel.UNSUPPORTED,
    "set_fps": SupportLevel.UNSUPPORTED,
    "set_exposure": SupportLevel.UNSUPPORTED,
    "set_gain": SupportLevel.UNSUPPORTED,
    "preserve_mono": SupportLevel.UNSUPPORTED,
    "device_discovery": SupportLevel.UNSUPPORTED,
    "stable_identity": SupportLevel.UNSUPPORTED,
    "hardware_trigger": SupportLevel.UNSUPPORTED,
    "hardware_frame_timestamps": SupportLevel.UNSUPPORTED,
}


@dataclass(frozen=True)
class CapturedFrame:
    """Frame plus software timestamp and optional backend timestamp metadata."""

    frame: np.ndarray | None
    software_timestamp: float
    timestamp_metadata: FrameTimestampMetadata | None = None

    def __iter__(self):
        """Backwards-compatible unpacking: frame, software_timestamp = backend.read()"""
        yield self.frame
        yield self.software_timestamp


class CameraBackend(ABC):
    """Abstract base class for camera backends."""

    OPTIONS_KEY: ClassVar[str] = ""  # override in subclasses if they want to support options

    def __init__(self, settings: CameraSettings):
        # Normalize to dataclass so all backends stay unchanged
        self.settings: CameraSettings = settings

    @classmethod
    def name(cls) -> str:
        """Return the backend identifier."""
        return cls.__name__.lower()

    @classmethod
    def is_available(cls) -> bool:
        """Return whether the backend can be used on this system."""
        return True

    @classmethod
    def static_capabilities(cls) -> dict[str, SupportLevel]:
        """Return a dict describing supported features for UI purposes."""
        return DEFAULT_CAPABILITIES

    @property
    def actual_pixel_format(self) -> str | None:
        return None

    @property
    def recommended_preserve_mono(self) -> bool | None:
        return None

    @classmethod
    def options_key(cls) -> str:
        """Return the key used to store this backend's options in CameraSettings."""
        return cls.OPTIONS_KEY

    @classmethod
    def parse_options(cls, settings: CameraSettings) -> Any:
        """Return a typed options object for this backend (or None)."""
        return None

    @classmethod
    def options_schema(cls) -> dict[str, Any] | None:
        """Optional: for UI/docs."""
        return None

    @classmethod
    def sanitize_for_probe(cls, settings: CameraSettings) -> CameraSettings:
        """
        Default: keep only the backend namespace and minimal safe toggles.
        Backends may override.
        """
        # shallow copy is fine if you deep-copy in factory already
        dc = settings.model_copy(deep=True)
        ns = (dc.properties or {}).get(cls.options_key(), {})
        dc.properties = {cls.options_key(): dict(ns)}
        return dc

    @classmethod
    def discover_devices(
        cls,
        *,
        max_devices: int = 10,
        should_cancel: callable[[], bool] | None = None,
        progress_cb: callable[[str], None] | None = None,
    ) -> list[DetectedCamera] | None:
        """
        Optional: return a rich list of devices without brute-force probing.
        Return None to signal 'not implemented' (factory falls back to probing).
        """
        return None

    @classmethod
    def rebind_settings(cls, settings: CameraSettings) -> CameraSettings:
        """
        Optional: update settings in-place (or return a modified copy) by using stable identity,
        e.g. device_id/VID/PID stored in settings.properties. Default: no-op.
        """
        return settings

    def stop(self) -> None:  # noqa B027
        """Optional: Request a graceful stop. No-op by default."""
        # Subclasses may override when they need to interrupt blocking reads.
        pass

    def device_name(self) -> str:
        """Return a human readable name for the device currently in use."""
        return self.settings.name

    @abstractmethod
    def open(self) -> None:
        """Open the capture device."""
        raise NotImplementedError

    @abstractmethod
    def read(self) -> CapturedFrame:
        """Read a frame and return the image with a timestamp.

        Every call must return a new image array, and the backend should not write to that
        array again. Once read() returns, consider the array as belonging to the caller, not the backend.
        Consumers can then keep the array without copying and may still be reading it from another thread
        after later read() calls.

        Do not fill the same array on every call. The next read() overwrites the previous
        frame while the inference thread may still be using it:

            ok = self._capture.read(self._frame)  # OpenCV writes into self._frame in place
            return CapturedFrame(self._frame, time.time())

        Do not return an array that points into the camera SDK's own memory.
        Copy the pixels out while you still hold the buffer, as the
        GenTL backend does:

            with acquirer.fetch() as buffer:
                component = buffer.payload.components[0]
                frame = np.asarray(component.data).reshape(component.height, component.width).copy()
            return CapturedFrame(frame, time.time())
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release the capture device."""
        raise NotImplementedError
