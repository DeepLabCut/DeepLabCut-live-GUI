# GUI benchmark

Measures DeepLabCut-live-GUI in its real main window with a fake camera, and compares source trees
(for example `master` against a branch). Use it after changes that could affect frame rates or the
GUI thread.

## Quick start (PowerShell)

Make a folder per version to compare (any checkout works; worktrees are convenient):

```powershell
git worktree add --detach ..\gui-base origin/master
# the version to test is your current checkout, or another worktree
```

Compare them:

```powershell
python tools\gui_bench\gui_bench.py compare `
  --trees base=..\gui-base new=. `
  --scenarios idle,inference `
  --model <path to an exported .pt> `
  --out <empty results folder>
```

The first tree is the baseline. Results: `summary.md` (table), `runs.jsonl` (every run),
`meta.json` (environment, git revision of each tree, options). Add `--max-regression 5` to exit
with code 1 when a tree is clearly more than 5% worse than the baseline on a scenario's main metric.

One measurement of one tree: `python tools\gui_bench\gui_bench.py run --root . --scenario idle --out <dir>`.

## Scenarios

| Scenario | What runs | Main metric | Other metrics |
|---|---|---|---|
| `idle` | the main window alone | `cpu_pct` (lower is better) | `layout_requests_per_s`, `paints_per_s` (both should be near 0) |
| `preview` | fake camera, no model | `camera_fps` | `display_fps`, `cpu_pct` |
| `inference` | fake camera and the model | `inference_fps` | `gap_ms_p95` (spacing of poses), `display_fps`, `camera_fps`, `cpu_pct` |
| `floor` | plain DLCLive, no GUI | `floor_ms_p50` | used as a control, see below |

- `cpu_pct` is process CPU time over wall time, in % of one core (it can exceed 100).
- `camera_fps` counts frames the fake camera produced: it falls below `--fps` when the camera
  thread is starved.
- `display_fps` counts paints of the video label.

## Options

`--fps --width --height` (fake camera), `--channels 1` (mono 2-D frames) or `3` (BGR),
`--rotation 0|90|180|270`, `--bbox`, `--device`, `--precision`, `--window WxH` (fixed window size:
the display path scales frames to it), `--seconds` (measurement), `--warmup`, `--onscreen`
(default is offscreen), `--repeats`, `--floor none|ends|each`.

## Reading the results

- Runs are interleaved (A B A B ...) so slow drifts in machine state hit every tree alike.
- The **floor** control times plain inference without the GUI, before and after (`--floor ends`)
  or around every run (`each`). If it moves by more than 5%, the summary says so: something else
  was using the machine, and small differences are not meaningful.
- The summary calls a difference better or worse only with at least 3 runs per tree and no
  overlap between the two trees' ranges; otherwise "within noise" or "too few runs".
- Compare runs from one `compare` call only. Onscreen and offscreen numbers differ (the display
  path costs differently), and so do different machines.

## Isolation from your setup

- **Settings**: every `QSettings` the GUI creates goes to an INI file in the results folder. Your
  own GUI settings are not read or written; no saved config is loaded or saved.
- **Camera**: the fake camera is defined in `worker.py` and registered for the benchmark process
  only, under the `opencv` backend name. It answers the GUI's startup availability check itself.
  Any attempt to open a real `cv2.VideoCapture` is counted (`real_capture_opens`, expected 0) and
  reported in the summary.
- **Dialogs**: message boxes are logged instead of shown, so nothing blocks a run.

## Limits

- Recording is not exercised.
- Works with trees from c8db693d (May 2026) to current `master`; it relies on some GUI internals
  (`_dlc`, the preview and inference buttons, `CameraFactory._ensure_backends_loaded`,
  `register_backend_direct`) and may need adjusting if those change.
- Tested on Windows only.
