"""DLCLive integration helpers."""

# dlclivegui/services/dlc_processor.py
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from dlclivegui.config import DLC_DO_LOG_TIMING, DLCProcessorSettings, ModelType
from dlclivegui.processors.processor_utils import (
    ProcessorSpec,
    create_spec_from_scan,
    instantiate_from_scan,
    log_processor_context,
    processor_builds_in_worker,
)
from dlclivegui.temp import Engine  # type: ignore # TODO use main package enum when released
from dlclivegui.utils.stats import WorkerTimingStats
from dlclivegui.utils.utils import format_thread_stack

logger = logging.getLogger(__name__)
STOP_WORKER_TIMEOUT = 10.0  # # seconds to wait in STOPPING state before scheduling background reaping

try:  # pragma: no cover - optional dependency
    from dlclive import (
        DLCLive,  # type: ignore
    )
except Exception as e:  # pragma: no cover - handled gracefully
    logger.error(f"dlclive package could not be imported: {e}")
    DLCLive = None  # type: ignore[assignment]


# Enable profiling to get more detailed timing metrics for debugging and optimization.
ENABLE_PROFILING = False


class PoseBackends(Enum):
    DLC_LIVE = auto()


class WorkerState(Enum):
    """Lifecycle of the DLCLive worker.

    IDLE -> STARTING -> RUNNING -> STOPPING -> STOPPED -> (activate()) -> IDLE
    """

    IDLE = auto()  # no worker; the next frame starts one (initial state, and after activate())
    STARTING = auto()  # worker building DLCLive; frames are ignored
    RUNNING = auto()  # frames are queued for the worker
    STOPPING = auto()  # stop requested; frames are ignored
    STOPPED = auto()  # after reset()/shutdown(); frames are ignored until activate()
    FAULTED = auto()  # worker failed; frames are ignored until reset()


# States in which the processor can be (re)configured: no worker thread exists.
_CONFIGURABLE_STATES = (WorkerState.IDLE, WorkerState.STOPPED)


@dataclass
class PoseResult:
    pose: np.ndarray | None
    timestamp: float
    packet: PosePacket | None = None


@dataclass(slots=True, frozen=True)
class PoseSource:
    backend: PoseBackends  # e.g. "DLCLive"
    model_type: ModelType | None = None


@dataclass(slots=True, frozen=True)
class PosePacket:
    schema_version: int = 0
    keypoints: np.ndarray | None = None
    keypoint_names: list[str] | None = None
    individual_ids: list[str] | None = None
    source: PoseSource = PoseSource(backend=PoseBackends.DLC_LIVE)
    raw: Any | None = None


def validate_pose_array(
    pose: Any, *, source_backend: PoseBackends | str = PoseBackends.DLC_LIVE, check_finite: bool = True
) -> np.ndarray:
    """
    Validate pose output shape and dtype.

    Accepted runner output shapes:
    - (K, 3): single-animal
    - (N, K, 3): multi-animal
    """
    try:
        arr = np.asarray(pose)
    except Exception as exc:
        raise ValueError(
            f"{source_backend} returned an invalid pose output format: could not convert to array ({exc})"
        ) from exc

    if arr.ndim not in (2, 3):
        raise ValueError(
            f"{source_backend} returned an invalid pose output format:"
            f" expected a 2D or 3D array, got ndim={arr.ndim}, shape={arr.shape!r}"
        )

    if arr.shape[-1] != 3:
        raise ValueError(
            f"{source_backend} returned an invalid pose output format:"
            f" expected last dimension size 3 (x, y, likelihood), got shape={arr.shape!r}"
        )

    if arr.ndim == 2 and arr.shape[0] <= 0:
        raise ValueError(f"{source_backend} returned an invalid pose output format: expected at least one keypoint")
    if arr.ndim == 3 and (arr.shape[0] <= 0 or arr.shape[1] <= 0):
        raise ValueError(
            f"{source_backend} returned an invalid pose output format:"
            f" expected at least one individual and one keypoint, got shape={arr.shape!r}"
        )

    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(
            f"{source_backend} returned an invalid pose output format: expected numeric values, got dtype={arr.dtype}"
        )

    if check_finite and not np.isfinite(arr).all():
        raise ValueError(f"{source_backend} returned an invalid pose output format: contains non-finite values")

    return arr


@dataclass
class ProcessorStats:
    """Statistics for DLC processor performance."""

    frames_enqueued: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    queue_size: int = 0
    processing_fps: float = 0.0
    average_latency: float = 0.0
    last_latency: float = 0.0
    # Profiling metrics
    avg_queue_wait: float = 0.0
    avg_inference_time: float = 0.0
    avg_signal_emit_time: float = 0.0
    avg_total_process_time: float = 0.0
    # Separated timing for GPU vs socket processor
    avg_gpu_inference_time: float = 0.0  # Pure model inference
    avg_processor_overhead: float = 0.0  # Socket processor overhead


class DLCLiveProcessor(QObject):
    """Background pose estimation using DLCLive with queue-based threading."""

    pose_ready = Signal(object)
    error = Signal(str)
    initialized = Signal(bool)
    frame_processed = Signal()

    def __init__(self) -> None:
        super().__init__()
        # DLCLive instance and config
        self._settings = DLCProcessorSettings()
        self._dlc: Any | None = None
        self._processor: Any | None = None
        self._processor_spec: ProcessorSpec | None = None
        self._processor_built_from_spec = False
        # Worker thread and queue
        self._queue: queue.Queue[Any] | None = None
        self._worker_thread: threading.Thread | None = None
        self._state = WorkerState.IDLE
        self._lifecycle_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._initialized = False
        ## Worker cleanup
        self._reaping = False
        self._pending_reset = False
        self._pending_processor_cleanup = False

        # Statistics tracking
        self._frames_enqueued = 0
        self._frames_processed = 0
        self._frames_dropped = 0
        self._latencies: deque[float] = deque(maxlen=60)
        self._processing_times: deque[float] = deque(maxlen=60)
        self._stats_lock = threading.Lock()

        # Profiling metrics
        self._queue_wait_times: deque[float] = deque(maxlen=60)
        self._inference_times: deque[float] = deque(maxlen=60)
        self._signal_emit_times: deque[float] = deque(maxlen=60)
        self._total_process_times: deque[float] = deque(maxlen=60)
        self._gpu_inference_times: deque[float] = deque(maxlen=60)
        self._processor_overhead_times: deque[float] = deque(maxlen=60)

        self._enqueue_timing = WorkerTimingStats(
            "DLCLiveEnqueue",
            logger=logger,
            log_interval=1.0,
            enabled=bool(DLC_DO_LOG_TIMING or ENABLE_PROFILING),
        )
        self._worker_timing = WorkerTimingStats(
            "DLCLiveWorker",
            logger=logger,
            log_interval=1.0,
            enabled=bool(DLC_DO_LOG_TIMING or ENABLE_PROFILING),
        )

    @staticmethod
    def get_model_backend(model_path: str) -> Engine:
        return Engine.from_model_path(model_path)

    def configure(
        self, settings: DLCProcessorSettings, processor: Any | None = None, processor_spec: ProcessorSpec | None = None
    ) -> None:
        with self._lifecycle_lock:
            if self._state not in _CONFIGURABLE_STATES:
                raise RuntimeError(
                    f"Cannot configure DLCLiveProcessor while it is {self._state.name.lower()}. Please stop it first."
                )
            if processor is not None and processor_spec is not None:
                raise ValueError(
                    "Cannot provide both a processor instance and a processor_spec. Please provide only one."
                )
            self._settings = settings
            self._processor = processor
            self._processor_spec = processor_spec
            self._processor_built_from_spec = False

    def reset(self, reset_processor_plugin: bool = False) -> None:
        """Stop the worker thread and drop the current DLCLive instance.

        Leaves the processor STOPPED (or STOPPING, if the worker does not exit in time): frames
        enqueued during or after the reset are ignored until activate() is called.
        """
        had_runtime = (
            self._worker_thread is not None or self._dlc is not None or self._initialized or reset_processor_plugin
        )

        stopped = self._stop_worker()
        if not stopped:
            with self._lifecycle_lock:
                self._pending_reset = True
                self._pending_processor_cleanup = (
                    self._pending_processor_cleanup or reset_processor_plugin or had_runtime
                )
            logger.warning(
                "Reset requested but worker thread is still alive; skipping DLCLive reset to avoid potential issues."
            )
            return

        if had_runtime and self._processor is not None:
            self._cleanup_processor()

        self._dlc = None
        self._initialized = False
        with self._stats_lock:
            self._frames_enqueued = 0
            self._frames_processed = 0
            self._frames_dropped = 0
            self._latencies.clear()
            self._processing_times.clear()
            self._queue_wait_times.clear()
            self._inference_times.clear()
            self._signal_emit_times.clear()
            self._total_process_times.clear()
            self._gpu_inference_times.clear()
            self._processor_overhead_times.clear()

    def _cleanup_processor(self) -> None:
        proc = self._processor
        if proc is None:
            return

        stop = getattr(proc, "stop", None)
        if callable(stop):
            try:
                log_processor_context(f"Stopping processor: {type(proc).__name__}", logger)
                stop()
            except Exception:
                logger.exception("Failed to stop processor cleanly")

        self._processor = None
        self._processor_built_from_spec = False

    def shutdown(self) -> None:
        stopped = self._stop_worker()
        if not stopped:
            with self._lifecycle_lock:
                self._pending_reset = True
                self._pending_processor_cleanup = True
            logger.warning(
                "Shutdown requested but worker thread is still alive; DLCLive instance may not be fully released."
            )
            return

        self._cleanup_processor()
        self._dlc = None
        self._initialized = False

    def activate(self) -> bool:
        """Move from STOPPED to IDLE, so that the next enqueued frame starts the worker.

        Call this when inference is (re)started. reset() and shutdown() end in STOPPED, where
        frames are ignored, so that a frame arriving while they run, or after they return,
        cannot start a new worker and build a second DLCLive.

        Returns False if the processor cannot start yet: the previous worker is still
        stopping (reset() timed out), or a worker is running or faulted (call reset() first).
        """
        with self._lifecycle_lock:
            if self._state == WorkerState.STOPPED:
                self._state = WorkerState.IDLE
            state = self._state
        if state != WorkerState.IDLE:
            logger.warning("Cannot activate DLCLiveProcessor in state %s", state.name)
            return False
        return True

    def _can_accept_frame_locked(self) -> bool:
        # lifecycle_lock must already be held
        return self._state in (WorkerState.IDLE, WorkerState.RUNNING) and not self._stop_event.is_set()

    def enqueue_frame(self, frame: np.ndarray, timestamp: float) -> None:
        """Queue a frame for inference; never block the caller.

        The frame is queued by reference, not copied. This is safe because a backend should not
        write to an array again once read() has returned it (see CameraBackend.read()).
        The worker takes its own copy in _prepare_input_frame, off the GUI thread.
        Frames replaced in the queue before the worker attends to them are not copied.
        """
        # Keep lifecycle lock held only for quick state checks and snapshots.
        with self._lifecycle_lock:
            if not self._can_accept_frame_locked():
                return
            t = self._worker_thread
            q = self._queue
            should_start = t is None or not t.is_alive()

        enq_time = time.perf_counter()

        if should_start:
            # Re-acquire the lifecycle lock to safely (re)start the worker if needed.
            with self._lifecycle_lock:
                # Re-check state in case it changed since the snapshot.
                if not self._can_accept_frame_locked():
                    return
                t = self._worker_thread
                if t is None or not t.is_alive():
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "Starting DLC worker from first frame: "
                            "shape=%s dtype=%s contiguous=%s strides=%s timestamp=%.6f",
                            frame.shape,
                            frame.dtype,
                            frame.flags["C_CONTIGUOUS"],
                            frame.strides,
                            timestamp,
                        )
                    self._start_worker_locked(frame, timestamp)

                    self._enqueue_timing.note_frame()
                    self._enqueue_timing.maybe_log()
                    return
                # Worker is now running; refresh queue snapshot.
                q = self._queue

        if q is None:
            return

        item = (frame, timestamp, enq_time)

        while True:
            try:
                with self._enqueue_timing.measure("DLC.enqueue.put"):
                    q.put_nowait(item)
                with self._stats_lock:
                    self._frames_enqueued += 1

                self._enqueue_timing.note_frame()
                self._enqueue_timing.maybe_log()
                return

            except queue.Full:
                try:
                    with self._enqueue_timing.measure("DLC.enqueue.drop_stale"):
                        q.get_nowait()
                        try:
                            q.task_done()
                        except ValueError:
                            pass

                    with self._stats_lock:
                        self._frames_dropped += 1

                except queue.Empty:
                    continue

    def get_stats(self) -> ProcessorStats:
        """Get current processing statistics."""
        queue_size = self._queue.qsize() if self._queue is not None else 0

        with self._stats_lock:
            avg_latency = sum(self._latencies) / len(self._latencies) if self._latencies else 0.0
            last_latency = self._latencies[-1] if self._latencies else 0.0

            # Compute processing FPS from processing times
            if len(self._processing_times) >= 2:
                duration = self._processing_times[-1] - self._processing_times[0]
                processing_fps = (len(self._processing_times) - 1) / duration if duration > 0 else 0.0
            else:
                processing_fps = 0.0

            # Profiling metrics
            avg_queue_wait = (
                sum(self._queue_wait_times) / len(self._queue_wait_times) if self._queue_wait_times else 0.0
            )
            avg_inference = sum(self._inference_times) / len(self._inference_times) if self._inference_times else 0.0
            avg_signal_emit = (
                sum(self._signal_emit_times) / len(self._signal_emit_times) if self._signal_emit_times else 0.0
            )
            avg_total = (
                sum(self._total_process_times) / len(self._total_process_times) if self._total_process_times else 0.0
            )
            avg_gpu = (
                sum(self._gpu_inference_times) / len(self._gpu_inference_times) if self._gpu_inference_times else 0.0
            )
            avg_proc_overhead = (
                sum(self._processor_overhead_times) / len(self._processor_overhead_times)
                if self._processor_overhead_times
                else 0.0
            )

            return ProcessorStats(
                frames_enqueued=self._frames_enqueued,
                frames_processed=self._frames_processed,
                frames_dropped=self._frames_dropped,
                queue_size=queue_size,
                processing_fps=processing_fps,
                average_latency=avg_latency,
                last_latency=last_latency,
                avg_queue_wait=avg_queue_wait,
                avg_inference_time=avg_inference,
                avg_signal_emit_time=avg_signal_emit,
                avg_total_process_time=avg_total,
                avg_gpu_inference_time=avg_gpu,
                avg_processor_overhead=avg_proc_overhead,
            )

    def _debug_log_dlc_runner_device(self) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return

        try:
            import torch

            logger.debug(
                "Torch CUDA state: available=%s built=%s device_count=%s current_device=%s device_name=%s "
                "allocated=%.2fMB reserved=%.2fMB",
                torch.cuda.is_available(),
                torch.backends.cuda.is_built(),
                torch.cuda.device_count(),
                torch.cuda.current_device() if torch.cuda.is_available() else None,
                torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() else None,
                torch.cuda.memory_allocated(0) / (1024 * 1024) if torch.cuda.is_available() else 0.0,
                torch.cuda.memory_reserved(0) / (1024 * 1024) if torch.cuda.is_available() else 0.0,
            )
        except Exception:
            logger.debug("Could not query torch CUDA state", exc_info=True)

        dlc = self._dlc
        runner = getattr(dlc, "runner", None)

        logger.debug(
            "DLCLive runner: type=%s runner.device=%r runner.model=%r runner.net=%r",
            type(runner).__name__ if runner is not None else None,
            getattr(runner, "device", None),
            type(getattr(runner, "model", None)).__name__ if getattr(runner, "model", None) is not None else None,
            type(getattr(runner, "net", None)).__name__ if getattr(runner, "net", None) is not None else None,
        )

        seen: set[int] = set()

        def walk(obj, path: str, depth: int = 0) -> None:
            if obj is None or depth > 7:
                return

            oid = id(obj)
            if oid in seen:
                return
            seen.add(oid)

            try:
                params = getattr(obj, "parameters", None)
                if callable(params):
                    first_param = next(iter(params()), None)
                    if first_param is not None:
                        logger.debug(
                            "Torch module at %s: parameter device=%s is_cuda=%s dtype=%s shape=%s",
                            path,
                            first_param.device,
                            first_param.is_cuda,
                            first_param.dtype,
                            tuple(first_param.shape),
                        )
            except Exception:
                pass

            for name in (
                "runner",
                "model",
                "net",
                "pose_model",
                "dlc_model",
                "module",
                "engine",
                "predictor",
                "detector",
                "backbone",
            ):
                try:
                    child = getattr(obj, name, None)
                except Exception:
                    child = None
                if child is not None:
                    walk(child, f"{path}.{name}", depth + 1)

        walk(self._dlc, "self._dlc")

    def _start_worker_locked(self, init_frame: np.ndarray, init_timestamp: float) -> None:
        # lifecycle_lock must already be held
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._queue = None
        self._stop_event.clear()
        self._state = WorkerState.STARTING
        log_processor_context("Starting DLCLive worker thread", logger)
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            args=(init_frame, init_timestamp),
            name="DLCLiveWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def _start_worker(self, init_frame: np.ndarray, init_timestamp: float) -> None:
        with self._lifecycle_lock:
            self._start_worker_locked(init_frame, init_timestamp)

    def _stop_worker(self) -> bool:
        with self._lifecycle_lock:
            t = self._worker_thread
            if t is None:
                self._state = WorkerState.STOPPED
                self._stop_event.clear()
                return True
            self._state = WorkerState.STOPPING
            self._stop_event.set()

        t.join(timeout=STOP_WORKER_TIMEOUT)
        if t.is_alive():
            qsize = self._queue.qsize() if self._queue is not None else -1
            logger.warning("DLC worker thread did not terminate cleanly (qsize=%s)\n%s", qsize, format_thread_stack(t))
            self._schedule_reap(t)
            return False

        # Normal cleanup
        with self._lifecycle_lock:
            self._worker_thread = None
            self._queue = None
            self._state = WorkerState.STOPPED
            self._stop_event.clear()
        return True

    def _schedule_reap(self, t: threading.Thread) -> None:
        with self._lifecycle_lock:
            if self._reaping:
                return
            self._reaping = True

        # ensure only one reaper
        def reap():
            should_cleanup = False
            try:
                t.join()  # wait without timeout in background
                with self._lifecycle_lock:
                    # only clean if we're still stopping this thread
                    if self._worker_thread is t:
                        self._worker_thread = None
                        self._queue = None
                        self._state = WorkerState.STOPPED
                        self._stop_event.clear()

                        if self._pending_reset:
                            should_cleanup = self._pending_processor_cleanup
                            self._dlc = None
                            self._initialized = False
                            self._pending_reset = False
                            self._pending_processor_cleanup = False

                        logger.warning("DLC worker thread stopped after the timeout and was cleaned up late.")

                if should_cleanup:  # worker joined, cleanup is safe
                    self._cleanup_processor()

            finally:
                with self._lifecycle_lock:
                    self._reaping = False

            logger.debug("[Stop worker] DLC worker thread reaped; processor is STOPPED again")

        threading.Thread(target=reap, name="DLCLiveReaper", daemon=True).start()

    @contextmanager
    def _timed_processor(self):
        """
        If a socket processor is attached, temporarily wrap its .process()
        to measure processor overhead time independently of GPU inference.
        Yields a one-element list [processor_overhead_seconds] or None when no processor.
        Always restores the original .process reference.
        """
        if self._processor is None:
            yield None
            return

        original = self._processor.process
        holder = [0.0]

        def timed_process(pose, _op=original, _holder=holder, **kwargs):
            start = time.perf_counter()
            try:
                with self._worker_timing.measure("DLC.processor.process"):
                    return _op(pose, **kwargs)
            finally:
                _holder[0] = time.perf_counter() - start

        self._processor.process = timed_process
        try:
            yield holder
        finally:
            # Restore even if inference/errors occur
            self._processor.process = original

    @staticmethod
    def _prepare_input_frame(frame: np.ndarray) -> np.ndarray:
        """Normalize camera frames for DLCLive inference.

        Always returns an array that does not share memory with ``frame``: frames are queued by
        reference (see enqueue_frame), so this is where the worker takes its own copy. Conversions
        below that already allocate a new array are not copied again.
        """
        src = np.asarray(frame)
        arr = src

        if arr.ndim == 2:
            # Mono8 / grayscale -> 3-channel
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Unsupported DLCLive input frame shape: {arr.shape}")

        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)

        arr = np.ascontiguousarray(arr)
        if np.may_share_memory(arr, src):
            arr = arr.copy()
        return arr

    def _process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        enqueue_time: float,
        *,
        queue_wait_time: float = 0.0,
    ) -> None:
        """
        Single source of truth for: inference -> (optional) processor timing -> signal emit -> stats.
        Updates: frames_processed, latency, processing timeline, profiling metrics.
        """
        if self._dlc is None:
            raise RuntimeError("DLCLive instance is not initialized.")
        # log_processor_context(f"DLCLiveProcessor._process_frame: timestamp={timestamp:.6f}", logger)
        # Time GPU inference (and processor overhead when present)
        with self._worker_timing.measure("DLC.prepare_frame"):
            frame = self._prepare_input_frame(frame)
        with self._timed_processor() as proc_holder:
            inference_start = time.perf_counter()

            with self._worker_timing.measure("DLC.process_frame"):
                processed_frame = self._dlc.process_frame(frame)

            with self._worker_timing.measure("DLC.runner.get_pose"):
                self._dlc.pose = self._dlc.runner.get_pose(processed_frame)

            # with self._worker_timing.measure("DLC.post_process_pose"):
            # raw_pose: Any = self._dlc._post_process_pose(processed_frame, frame_time=timestamp)

            inference_time = time.perf_counter() - inference_start
        with self._worker_timing.measure("DLC.validate_pose"):
            pose_arr: np.ndarray = validate_pose_array(self._dlc.pose, source_backend=PoseBackends.DLC_LIVE)
        pose_packet = PosePacket(
            schema_version=0,
            keypoints=pose_arr,
            keypoint_names=None,
            individual_ids=None,
            source=PoseSource(backend=PoseBackends.DLC_LIVE, model_type=self._settings.model_type),
            raw=pose_arr,
        )

        processor_overhead = 0.0
        gpu_inference_time = inference_time
        if proc_holder is not None:
            processor_overhead = proc_holder[0]
            gpu_inference_time = max(0.0, inference_time - processor_overhead)

        # Emit pose (measure signal overhead)
        signal_start = time.perf_counter()
        with self._worker_timing.measure("DLC.emit.pose_ready"):
            self.pose_ready.emit(PoseResult(pose=pose_packet.keypoints, timestamp=timestamp, packet=pose_packet))
        signal_time = time.perf_counter() - signal_start

        end_ts = time.perf_counter()
        latency = end_ts - enqueue_time
        # service_time_no_queue = signal_time + inference_time (includes processor overhead when present)
        # Actual end-to-end time from enqueue to signal emit
        total_process_time = end_ts - enqueue_time

        with self._stats_lock:
            self._frames_processed += 1
            self._latencies.append(latency)
            self._processing_times.append(end_ts)
            if ENABLE_PROFILING:
                self._queue_wait_times.append(queue_wait_time)
                self._inference_times.append(inference_time)
                self._signal_emit_times.append(signal_time)
                self._total_process_times.append(total_process_time)
                self._gpu_inference_times.append(gpu_inference_time)
                self._processor_overhead_times.append(processor_overhead)

        self._worker_timing.note_frame()
        self._worker_timing.maybe_log()
        self.frame_processed.emit()

    def _worker_loop(self, init_frame: np.ndarray, init_timestamp: float) -> None:
        try:
            # -------- Initialization --------
            if not self._settings.model_path:
                raise RuntimeError("No DLCLive model path configured.")

            log_processor_context("DLCLiveProcessor._worker_loop", logger)
            with self._worker_timing.measure("DLC.build_options"):
                dyn = self._settings.dynamic
                if not isinstance(dyn, (list, tuple)) or len(dyn) != 3:
                    try:
                        dyn = dyn.to_tuple()
                    except Exception as e:
                        raise RuntimeError("Invalid dynamic crop settings format.") from e
                enabled, margin, max_missing = dyn

                custom_proc = None

                if self._processor is not None:
                    custom_proc = self._processor
                    log_processor_context(
                        f"Using existing processor instance: {type(custom_proc).__name__}",
                        logger,
                    )

                elif self._processor_spec is not None:
                    log_processor_context(
                        f"Building processor from spec: {self._processor_spec.name}",
                        logger,
                    )
                    custom_proc = self._processor_spec.build()

                    with self._lifecycle_lock:
                        self._processor = custom_proc
                        self._processor_built_from_spec = True

                else:
                    custom_proc = None

                options = {
                    "model_path": self._settings.model_path,
                    "model_type": self._settings.model_type,
                    "processor": custom_proc,
                    "dynamic": [enabled, margin, max_missing],
                    "resize": self._settings.resize,
                    "precision": self._settings.precision,
                    "single_animal": self._settings.single_animal,
                }
                if self._settings.device is not None:
                    options["device"] = self._settings.device

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "DLC worker starting: model_path=%s model_type=%s device=%s "
                    "init_frame_shape=%s dtype=%s contiguous=%s",
                    self._settings.model_path,
                    self._settings.model_type,
                    self._settings.device,
                    init_frame.shape,
                    init_frame.dtype,
                    init_frame.flags["C_CONTIGUOUS"],
                )

            try:
                if DLCLive is None:
                    raise RuntimeError(
                        "DLCLive class is not available. Ensure the dlclive package is installed and can be imported."
                    )
                with self._worker_timing.measure("DLC.construct"):
                    self._dlc = DLCLive(**options)
                    log_processor_context("DLCLive instance constructed", logger)
                self._worker_timing.maybe_log()
            except Exception as exc:
                self._worker_timing.note_error()
                self._worker_timing.maybe_log()
                with self._lifecycle_lock:
                    self._state = WorkerState.FAULTED
                raise RuntimeError(
                    f"Failed to initialize DLCLive with model '{self._settings.model_path}': {exc}"
                ) from exc

            if self._stop_event.is_set():
                logger.debug("DLC worker stop requested during construction; exiting before init_inference.")
                return

            with self._worker_timing.measure("DLC.prepare_init_frame"):
                init_frame = self._prepare_input_frame(init_frame)

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Calling DLCLive.init_inference with frame shape=%s dtype=%s contiguous=%s",
                    init_frame.shape,
                    init_frame.dtype,
                    init_frame.flags["C_CONTIGUOUS"],
                )
            # First inference to initialize
            with self._worker_timing.measure("DLC.init_inference"):
                self._dlc.init_inference(init_frame)
                log_processor_context("DLCLive init_inference completed", logger)

            self._debug_log_dlc_runner_device()
            self._worker_timing.note_frame()
            self._worker_timing.maybe_log()

            if self._stop_event.is_set():
                logger.debug("DLC worker stop requested after init_inference; exiting before RUNNING state.")
                return

            # Pass DLCLive cfg to processor if available
            if hasattr(self._dlc, "processor") and hasattr(self._dlc.processor, "set_dlc_cfg"):
                with self._worker_timing.measure("DLC.processor.set_dlc_cfg"):
                    self._dlc.processor.set_dlc_cfg(getattr(self._dlc, "cfg", None))

            self._initialized = True
            self.initialized.emit(True)
            with self._lifecycle_lock:
                if self._stop_event.is_set():
                    logger.debug("DLC worker stop requested before RUNNING state; exiting.")
                    return

                self._queue = queue.Queue(maxsize=1)
                self._state = WorkerState.RUNNING

            logger.info("DLCLive model initialized successfully")

            # Emit pose for init frame & update stats (not dequeued)
            self._process_frame(init_frame, init_timestamp, time.perf_counter(), queue_wait_time=0.0)
            with self._stats_lock:
                self._frames_enqueued += 1

        except Exception as exc:
            logger.exception("Failed to initialize DLCLive", exc_info=exc)
            with self._lifecycle_lock:
                self._state = WorkerState.FAULTED
            self.error.emit(str(exc))
            self.initialized.emit(False)
            return

        q = (
            self._queue
        )  # Assign to local to avoid issues if self._queue is set to None during shutdown while loop is still running.
        if q is None:
            logger.warning("Worker started without a queue; exiting")
            with self._lifecycle_lock:
                self._state = WorkerState.FAULTED
            self.error.emit("Worker started without a queue")
            return

        # -------- Main processing loop: stop-flag + timed get + drain --------
        # NOTE: We never exit early unless _stop_event is set.
        while True:
            # If stop requested, only exit when queue is empty
            if self._stop_event.is_set():
                if q is not None:
                    try:
                        frame, ts, enq = q.get_nowait()
                    except queue.Empty:
                        # NOW it is safe to exit
                        break
                    else:
                        # Still work to do, process one
                        try:
                            self._process_frame(frame, ts, enq, queue_wait_time=0.0)
                        except Exception as exc:
                            self._worker_timing.note_error()
                            self._worker_timing.maybe_log()
                            logger.exception("Pose inference failed", exc_info=exc)
                            self.error.emit(str(exc))
                        finally:
                            try:
                                q.task_done()
                            except ValueError:
                                pass
                        continue  # check stop_event again WITHOUT breaking

            # Normal operation: timed get
            try:
                wait_start = time.perf_counter()
                with self._worker_timing.measure("DLC.queue_wait"):
                    item = q.get(timeout=0.05)
                queue_wait_time = time.perf_counter() - wait_start
            except queue.Empty:
                continue
            except Exception as exc:
                self._worker_timing.note_error()
                self._worker_timing.maybe_log()
                logger.exception("Error getting item from queue", exc_info=exc)
                with self._lifecycle_lock:
                    self._state = WorkerState.FAULTED
                self.error.emit(str(exc))
                break

            try:
                frame, ts, enq = item
                self._process_frame(frame, ts, enq, queue_wait_time=queue_wait_time)
            except Exception as exc:
                self._worker_timing.note_error()
                self._worker_timing.maybe_log()
                logger.exception("Pose inference failed", exc_info=exc)
                self.error.emit(str(exc))
            finally:
                try:
                    q.task_done()
                except ValueError:
                    pass

        logger.info("DLC worker thread exiting")

        self._worker_timing.maybe_log()


class DLCService:
    """Wrap DLCLiveProcessor lifecycle & configuration."""

    def __init__(self):
        self._proc = DLCLiveProcessor()
        self.active = False
        self._last_pose: PoseResult | None = None
        self._processor_info = None

    @property
    def processor(self):
        return self._proc._processor

    # Expose key signals (to let MainWindow connect easily)
    @property
    def pose_ready(self):
        return self._proc.pose_ready

    @property
    def error(self):
        return self._proc.error

    @property
    def initialized(self):
        return self._proc.initialized

    def enqueue(self, frame, ts):
        self._proc.enqueue_frame(frame, ts)

    def configure(self, settings: DLCProcessorSettings, scanned_processors: dict, selected_key) -> bool:
        with self._proc._lifecycle_lock:
            if self._proc._state not in _CONFIGURABLE_STATES:
                raise RuntimeError(
                    f"Cannot configure DLCLiveProcessor while it is {self._proc._state.name.lower()}."
                    " Please stop it first."
                )

        processor = None
        processor_spec = None

        if selected_key is not None and scanned_processors:
            try:
                processor_info = scanned_processors[selected_key]
                processor_class = processor_info["class"]

                if processor_builds_in_worker(processor_class):
                    processor_spec = create_spec_from_scan(scanned_processors, selected_key)

                    log_processor_context(
                        f"DLCLiveProcessor.configure - SPEC: {processor_class.__name__}",
                        logger,
                    )
                else:
                    processor = instantiate_from_scan(scanned_processors, selected_key)

                    log_processor_context(
                        f"DLCLiveProcessor.configure - INSTANCE: {type(processor).__name__}",
                        logger,
                    )

            except Exception as exc:
                logger.error("Failed to configure processor: %s", exc, exc_info=True)
                return False

        self._proc.configure(settings, processor=processor, processor_spec=processor_spec)
        return True

    def start(self):
        self._proc.reset()
        self.active = True

    def stop(self):
        self.active = False
        self._proc.reset(reset_processor_plugin=True)
        self._last_pose = None

    def stats(self) -> ProcessorStats:
        return self._proc.get_stats()

    def last_pose(self) -> PoseResult | None:
        return self._last_pose
