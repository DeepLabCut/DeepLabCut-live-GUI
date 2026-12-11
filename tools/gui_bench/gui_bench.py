"""Benchmark DeepLabCut-live-GUI source trees with a fake camera, and compare them.

  python gui_bench.py run --root <tree> --scenario inference --model <.pt> --out <dir>
  python gui_bench.py compare --trees base=<tree> new=<tree> --scenarios idle,inference \
      --model <.pt> --out <dir> [--repeats 4] [--floor ends] [--max-regression 5]

Each measurement runs in its own process (worker.py). `compare` interleaves the trees
(A B A B ...), records the environment and each tree's git revision, writes every run to
runs.jsonl, and a summary table (median, range, change against the first tree) to summary.md.
With --max-regression, it exits 1 when a tree is clearly worse than the first one on a scenario's
main metric: worse by more than that percentage, with no overlap between the two ranges.

See README.md for the scenarios, metrics and isolation from the user's setup.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker.py"

# metric, direction (+1 higher is better, -1 lower is better); the first one is the main metric.
METRICS = {
    "inference": [("inference_fps", +1), ("gap_ms_p95", -1), ("display_fps", +1), ("camera_fps", +1), ("cpu_pct", -1)],
    "preview": [("camera_fps", +1), ("display_fps", +1), ("cpu_pct", -1)],
    "idle": [("cpu_pct", -1), ("layout_requests_per_s", -1), ("paints_per_s", -1)],
}
MIN_RUNS = 3  # per tree, before the summary calls a difference better or worse
SCENARIO_OPTIONS = (
    "seconds",
    "warmup",
    "fps",
    "width",
    "height",
    "channels",
    "rotation",
    "device",
    "precision",
    "window",
)


def add_scenario_options(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", help="exported DLC model (.pt); needed for inference and the floor control")
    ap.add_argument("--onscreen", action="store_true", help="show the window (default: offscreen)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--channels", type=int, choices=(1, 3), default=3)
    ap.add_argument("--rotation", type=int, choices=(0, 90, 180, 270), default=0)
    ap.add_argument("--bbox", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--precision", default="FP32")
    ap.add_argument("--window", default="1400x900")


def worker_cmd(args, scenario: str, root: str | None, out: Path) -> list[str]:
    cmd = [sys.executable, str(WORKER), "--scenario", scenario, "--out", str(out)]
    if root:
        cmd += ["--root", root]
    if args.model:
        cmd += ["--model", args.model]
    for name in SCENARIO_OPTIONS:
        cmd += [f"--{name}", str(getattr(args, name))]
    if args.onscreen:
        cmd.append("--onscreen")
    if args.bbox:
        cmd.append("--bbox")
    return cmd


def run_worker(cmd: list[str], timeout: float = 600) -> dict:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if not lines:
        return {"error": f"rc={proc.returncode}", "stderr_tail": proc.stderr[-800:]}
    return json.loads(lines[-1])


def git_rev(path: str) -> dict:
    def git(*a: str) -> str:
        r = subprocess.run(["git", "-C", path, *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    changed = [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines() if line]
    return {"rev": git("rev-parse", "--short", "HEAD") or None, "modified_files": len(changed)}


def environment() -> dict:
    env = {"platform": platform.platform(), "python": platform.python_version()}
    for mod in ("PySide6", "numpy", "cv2", "torch", "dlclive"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception as exc:  # report, never fail on metadata
            env[mod] = f"unavailable ({type(exc).__name__})"
    try:
        from PySide6.QtCore import qVersion

        env["Qt"] = qVersion()
    except Exception:
        pass
    try:
        import torch

        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return env


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def summarize(records: list[dict], tree_names: list[str], scenarios: list[str]) -> tuple[str, list[tuple[str, float]]]:
    """Markdown table, and (description, change in %) for each clear regression of a main metric."""
    lines: list[str] = []
    regressions: list[tuple[str, float]] = []
    base = tree_names[0]
    for scenario in scenarios:
        lines.append(f"\n### {scenario}\n")
        lines.append(f"| metric | tree | median | range | spread | vs {base} |")
        lines.append("|---|---|---|---|---|---|")
        for metric, direction in METRICS[scenario]:
            values = {
                t: [r[metric] for r in records if r.get("tree") == t and r.get("scenario") == scenario
                    and isinstance(r.get(metric), (int, float))]
                for t in tree_names
            }  # fmt: skip
            if not values[base]:
                continue
            b_med, b_lo, b_hi = statistics.median(values[base]), min(values[base]), max(values[base])
            for t in tree_names:
                v = values[t]
                if not v:
                    lines.append(f"| {metric} | {t} | - | - | - | - |")
                    continue
                med, lo, hi = statistics.median(v), min(v), max(v)
                spread = f"{100 * (hi - lo) / med:.0f}%" if med else "-"
                if t == base:
                    verdict = "baseline"
                else:
                    delta = 100 * (med - b_med) / b_med if b_med else float("nan")
                    # A verdict needs MIN_RUNS per tree: with fewer, ranges barely mean anything.
                    enough = len(v) >= MIN_RUNS and len(values[base]) >= MIN_RUNS
                    separate = enough and (hi < b_lo or lo > b_hi)
                    better = (med - b_med) * direction > 0
                    if not enough:
                        word = f"too few runs for a verdict, need {MIN_RUNS}"
                    else:
                        word = ("better" if better else "worse") if separate else "within noise"
                    verdict = f"{delta:+.1f}% ({word})"
                    if metric == METRICS[scenario][0][0] and separate and not better:
                        regressions.append((f"{scenario}/{metric}: {t} {delta:+.1f}% vs {base}", delta))
                lines.append(f"| {metric} | {t} | {med:g} | {lo:g} to {hi:g} | {spread} | {verdict} |")
    return "\n".join(lines), regressions


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_run(args) -> int:
    out = Path(args.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    print(json.dumps(run_worker(worker_cmd(args, args.scenario, args.root, out))))
    return 0


def cmd_compare(args) -> int:
    trees = dict(t.split("=", 1) for t in args.trees)
    names = list(trees)
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for s in scenarios:
        if s not in METRICS:
            raise SystemExit(f"unknown scenario {s!r}; choose from {', '.join(METRICS)}")
    needs_model = "inference" in scenarios or args.floor != "none"
    if needs_model and not args.model:
        raise SystemExit("--model is required for the inference scenario and the floor control")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": environment(),
        "trees": {n: {"path": str(Path(p).resolve()), **git_rev(p)} for n, p in trees.items()},
        "options": {k: getattr(args, k) for k in (*SCENARIO_OPTIONS, "onscreen", "bbox", "repeats", "floor")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    records: list[dict] = []
    log = (out / "runs.jsonl").open("a")

    def emit(rec: dict) -> None:
        records.append(rec)
        line = json.dumps(rec)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def floor(label: str) -> None:
        res = run_worker(worker_cmd(args, "floor", None, out / "_floor"))
        emit({"control": label, **res})

    try:
        if args.floor == "ends":
            floor("floor_start")
        for i in range(args.repeats):
            for scenario in scenarios:
                for name, path in trees.items():
                    if args.floor == "each":
                        floor("floor_before")
                    run_dir = out / "_run"
                    shutil.rmtree(run_dir, ignore_errors=True)  # fresh settings for every run
                    res = run_worker(worker_cmd(args, scenario, path, run_dir))
                    emit({"repeat": i, "tree": name, **res, "scenario": scenario})
        if args.floor == "ends":
            floor("floor_end")
    finally:
        log.close()

    table, regressions = summarize(records, names, scenarios)
    floors = [r.get("floor_ms_p50") for r in records if r.get("control")]
    floors = [f for f in floors if isinstance(f, (int, float))]
    header = [
        "# GUI benchmark",
        "",
        f"- Started: {meta['started']}",
        f"- Environment: {json.dumps(meta['environment'])}",
        *[f"- Tree `{n}`: {t['path']} at {t['rev']} ({t['modified_files']} modified files)"
          for n, t in meta["trees"].items()],
        f"- Options: {json.dumps(meta['options'])}",
    ]  # fmt: skip
    if floors:
        drift = 100 * (max(floors) - min(floors)) / min(floors)
        note = "; machine load changed; treat results with care" if drift > 5 else ""
        header.append(f"- Floor control (plain inference, ms/frame): {', '.join(f'{f:g}' for f in floors)}{note}")
    errors = [r for r in records if r.get("error")]
    if errors:
        header.append(f"- **{len(errors)} run(s) failed**; see runs.jsonl")
    opens = sum(r.get("real_capture_opens") or 0 for r in records)
    if opens:
        header.append(f"- **A real camera was opened {opens} time(s)**")
    summary = "\n".join(header) + "\n" + table + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    if args.max_regression is not None:
        bad = [text for text, delta in regressions if abs(delta) > args.max_regression]
        if bad:
            print("Regressions:\n  " + "\n  ".join(bad))
            return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="one measurement of one tree")
    p_run.add_argument("--root", help="source tree (not needed for floor)")
    p_run.add_argument("--scenario", choices=(*METRICS, "floor"), required=True)
    p_run.add_argument("--out", required=True)
    add_scenario_options(p_run)
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="interleaved runs of several trees, with a summary")
    p_cmp.add_argument("--trees", nargs="+", required=True, help="name=path; the first is the baseline")
    p_cmp.add_argument("--scenarios", default="inference", help=f"comma-separated: {', '.join(METRICS)}")
    p_cmp.add_argument("--repeats", type=int, default=4)
    p_cmp.add_argument("--floor", choices=("none", "ends", "each"), default="ends", help="plain-inference control")
    p_cmp.add_argument("--max-regression", type=float, default=None, help="exit 1 above this %% (main metric)")
    p_cmp.add_argument("--out", required=True)
    add_scenario_options(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
