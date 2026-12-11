"""One benchmark measurement of DeepLabCut-live-GUI, in this process, for one source tree.

Called by gui_bench.py (one process per measurement). Prints one JSON line.

Scenarios
  idle       the main window alone: layout/paint event rates and CPU. Catches busy loops.
  preview    fake camera, no model: camera and display rates, CPU.
  inference  fake camera + model: inference rate and spacing, display rate, CPU.
  floor      plain DLCLive.get_pose, no GUI: a control for machine load.

Isolation from the user's setup
  - QSettings is replaced before the GUI is imported: all settings go to an INI file in --out.
    Saved configs are never loaded or written (the config is built in memory).
  - The camera is a fake defined here, registered for this process only under the "opencv"
    backend name. It answers the GUI's startup availability check itself, and any attempt to
    open a real cv2.VideoCapture is counted ("real_capture_opens", expected 0).
  - Modal dialogs are replaced by log lines. Offscreen unless --onscreen.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=("idle", "preview", "inference", "floor"), required=True)
    ap.add_argument("--root", help="source tree to import dlclivegui from (not needed for floor)")
    ap.add_argument("--model", help="exported DLC model (.pt); inference and floor only")
    ap.add_argument("--out", required=True, help="scratch directory for this measurement")
    ap.add_argument("--onscreen", action="store_true")
    ap.add_argument("--seconds", type=float, default=10.0, help="measurement window")
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--fps", type=float, default=50.0, help="fake camera frame rate")
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--channels", type=int, choices=(1, 3), default=3, help="1 = mono (2-D) frames, 3 = BGR")
    ap.add_argument("--rotation", type=int, choices=(0, 90, 180, 270), default=0)
    ap.add_argument("--bbox", action="store_true", help="enable the bounding-box overlay")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--precision", default="FP32")
    ap.add_argument("--window", default="1400x900", help="main window size, WxH")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# floor: no GUI at all
# ---------------------------------------------------------------------------


def run_floor(args) -> dict:
    import warnings

    warnings.filterwarnings("ignore")
    import numpy as np
    from dlclive import DLCLive

    dlc = DLCLive(
        model_path=args.model, model_type="pytorch", device=args.device, precision=args.precision, single_animal=True
    )
    shape = (args.height, args.width) if args.channels == 1 else (args.height, args.width, 3)
    frame = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    dlc.init_inference(frame)
    for _ in range(20):
        dlc.get_pose(frame)
    times = []
    t_end = time.perf_counter() + args.seconds
    while time.perf_counter() < t_end:
        t = time.perf_counter()
        dlc.get_pose(frame)
        times.append(time.perf_counter() - t)
    ms = np.array(times) * 1000
    out = {"frames": len(times), "floor_ms_p50": round(float(np.median(ms)), 2)}
    out["floor_ms_p95"] = round(float(np.percentile(ms, 95)), 2)
    try:
        import torch

        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# GUI scenarios
# ---------------------------------------------------------------------------


def build_config(args, out: Path) -> dict:
    cam = {
        "name": "Bench fake camera",
        "index": 0,
        "backend": "opencv",
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "exposure": 0,
        "gain": 0.0,
        "crop_x0": 0,
        "crop_y0": 0,
        "crop_x1": 0,
        "crop_y1": 0,
        "max_devices": 3,
        "rotation": args.rotation,
        "enabled": True,
        "properties": {"opencv": {}},
    }
    model = Path(args.model).resolve() if args.model else None
    return {
        "version": 1,
        "camera": cam,
        "multi_camera": {"cameras": [cam], "max_cameras": 4, "tile_layout": "auto"},
        "dlc": {
            "model_path": str(model) if model else "",
            "model_directory": str(model.parent) if model else "",
            "device": args.device,
            "dynamic": {"enabled": False, "margin": 0.5, "max_missing_frames": 10},
            "resize": 1.0,
            "precision": args.precision,
            "additional_options": {},
            "model_type": "pytorch",
            "single_animal": True,
        },
        "recording": {
            "enabled": False,
            "directory": str(out / "rec"),
            "filename": "bench",
            "container": "mp4",
            "codec": "libx264",
            "crf": 23,
        },
        "bbox": {"enabled": bool(args.bbox), "x0": 115, "y0": 45, "x1": 577, "y1": 510},
        "visualization": {"p_cutoff": 0.6, "colormap": "hot", "bbox_color": [0, 0, 255]},
    }


def run_gui(args) -> dict:
    if not args.onscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    log = logging.getLogger("gui_bench")

    # Settings isolation: before anything imports dlclivegui.
    import PySide6.QtCore as QtCore

    ini = str(out / "qsettings.ini")
    real_qsettings = QtCore.QSettings

    class BenchQSettings(real_qsettings):
        def __init__(self, *_a, **_k):
            super().__init__(ini, real_qsettings.Format.IniFormat)

    QtCore.QSettings = BenchQSettings

    import cv2

    real_capture_opens: list[str] = []
    real_video_capture = cv2.VideoCapture

    def guarded_video_capture(*a, **k):
        real_capture_opens.append(repr(a)[:80])
        return real_video_capture(*a, **k)

    cv2.VideoCapture = guarded_video_capture

    import numpy as np
    from PySide6.QtCore import QEvent, QObject, Qt, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    import dlclivegui

    if not Path(dlclivegui.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"imported dlclivegui from {dlclivegui.__file__}, not from {root}")

    def _nomodal(kind):
        def f(*a, **k):
            log.warning("QMessageBox.%s: %s", kind, " | ".join(str(x) for x in a[1:3]))
            return QMessageBox.StandardButton.Ok

        return staticmethod(f)

    for kind in ("warning", "critical", "information", "question"):
        setattr(QMessageBox, kind, _nomodal(kind))

    app = QApplication.instance() or QApplication([])

    from dlclivegui.cameras import base as cam_base
    from dlclivegui.cameras import factory as cam_factory
    from dlclivegui.config import ApplicationSettings
    from dlclivegui.gui import main_window as mw

    cam_factory._ensure_backends_loaded()
    from dlclivegui.cameras.backends.opencv_backend import OpenCVCameraBackend

    captured_cls = getattr(cam_base, "CapturedFrame", None)  # newer trees; older ones return (frame, ts)
    shape = (args.height, args.width) if args.channels == 1 else (args.height, args.width, 3)
    template = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    period = 1.0 / args.fps
    produced = [0]

    class FakeCamera(OpenCVCameraBackend):
        @staticmethod
        def quick_ping(*_a, **_k) -> bool:
            return True

        def open(self) -> None:
            self._next = time.perf_counter()

        def read(self):
            self._next += period
            delay = self._next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self._next = time.perf_counter()
            frame = template.copy()  # a fresh array per frame, like cv2 retrieve()
            frame.flat[0] = produced[0] & 0xFF
            produced[0] += 1
            ts = time.time()
            if captured_cls is not None:
                return captured_cls(frame=frame, software_timestamp=ts, timestamp_metadata=None)
            return frame, ts

        def close(self) -> None:
            pass

        def stop(self) -> None:
            pass

        @property
        def actual_fps(self):
            return args.fps

        @property
        def actual_resolution(self):
            return (args.width, args.height)

    cam_base.register_backend_direct("opencv", FakeCamera)

    config = ApplicationSettings.from_dict(build_config(args, out))
    win = mw.DLCLiveMainWindow(config)
    w, h = (int(v) for v in args.window.lower().split("x"))
    win.showNormal()
    win.resize(w, h)
    win.move(40, 40)

    class EventCounter(QObject):
        """Counts selected event types. Installed only where needed: each call takes the GIL."""

        def __init__(self, types):
            super().__init__()
            self.types = {t: 0 for t in types}
            self.on = False

        def eventFilter(self, _obj, event):
            if self.on:
                t = event.type()
                if t in self.types:
                    self.types[t] += 1
            return False

    LR, PAINT = QEvent.Type.LayoutRequest, QEvent.Type.Paint
    app_counter = EventCounter((LR, PAINT))
    if args.scenario == "idle":
        app.installEventFilter(app_counter)  # idle only: an app-wide filter would load busy scenarios
    label = getattr(win, "video_label", None)
    label_counter = EventCounter((PAINT,))
    if label is not None:
        label.installEventFilter(label_counter)

    done: list[float] = []
    if args.scenario == "inference":
        # Completion times recorded on the worker thread: no polling from the GUI thread.
        win._dlc.frame_processed.connect(lambda: done.append(time.perf_counter()), Qt.ConnectionType.DirectConnection)

    result: dict = {"scenario": args.scenario}
    state = {"phase": "start", "t": time.perf_counter()}

    def begin_measure(now: float) -> None:
        state.update(phase="measure", t=now, cpu=time.process_time(), frames0=produced[0])
        app_counter.on = label_counter.on = True

    def tick() -> None:
        now = time.perf_counter()
        el = now - state["t"]
        ph = state["phase"]
        if ph == "start" and el > 1.0:
            if args.scenario == "idle":
                state.update(phase="warmup", t=now)
            else:
                win.preview_button.click()
                state.update(phase="preview", t=now)
        elif ph == "preview" and el > 2.0:
            if args.scenario == "inference":
                win.start_inference_button.click()
                state.update(phase="init", t=now)
            else:
                state.update(phase="warmup", t=now)
        elif ph == "init":
            if getattr(win._dlc, "_initialized", False):
                state.update(phase="warmup", t=now)
            elif el > 120:
                result["error"] = "inference init timeout"
                finish()
        elif ph == "warmup" and el > args.warmup:
            begin_measure(now)
        elif ph == "measure" and el > args.seconds:
            app_counter.on = label_counter.on = False
            wall = now - state["t"]
            result["cpu_pct"] = round(100 * (time.process_time() - state["cpu"]) / wall, 1)
            if args.scenario == "idle":
                result["layout_requests_per_s"] = round(app_counter.types[LR] / wall, 1)
                result["paints_per_s"] = round(app_counter.types[PAINT] / wall, 1)
            else:
                result["camera_fps"] = round((produced[0] - state["frames0"]) / wall, 1)
                result["display_fps"] = round(label_counter.types[PAINT] / wall, 1) if label is not None else None
            if args.scenario == "inference":
                t0 = state["t"]
                ts = np.array([t for t in list(done) if t0 <= t <= now])
                result["frames"] = int(ts.size)
                result["inference_fps"] = round(float(ts.size / wall), 2)
                gaps = np.diff(ts) * 1000 if ts.size > 2 else np.array([np.nan])
                result["gap_ms_p50"] = round(float(np.percentile(gaps, 50)), 2)
                result["gap_ms_p95"] = round(float(np.percentile(gaps, 95)), 2)
                result["gap_ms_max"] = round(float(np.max(gaps)), 2)
            finish()

    def finish() -> None:
        timer.stop()
        try:
            if args.scenario == "inference":
                win.stop_inference_button.click()
            if args.scenario != "idle":
                win.stop_preview_button.click()
        finally:
            result["real_capture_opens"] = len(real_capture_opens)
            QTimer.singleShot(1500, app.quit)

    timer = QTimer()
    timer.setInterval(100)
    timer.timeout.connect(tick)
    timer.start()
    QTimer.singleShot(int(1000 * (args.seconds + args.warmup + 200)), app.quit)
    app.exec()
    win.close()
    if "cpu_pct" not in result and "error" not in result:
        result["error"] = "run ended before measuring"
    return result


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(threadName)s %(name)s: %(message)s")
    if args.scenario in ("inference", "floor") and not args.model:
        raise SystemExit("--model is required for the inference and floor scenarios")
    if args.scenario != "floor" and not args.root:
        raise SystemExit("--root is required for GUI scenarios")
    res = run_floor(args) if args.scenario == "floor" else run_gui(args)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
