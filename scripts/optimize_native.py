#!/usr/bin/env python3
"""Optuna Bayesian optimisation for native demosaic parameters.

Finds parameter settings for `--fusion native` that match or surpass
`--fusion libraw` on a composite quality score (sharpness, artifacts, noise).

Usage:
    python3 scripts/optimize_native.py [--n-trials 100] [--raw-dir DIR]

Requirements:
    pip install optuna numpy pillow
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Restrict NumPy/BLAS internal threading — must be set before numpy import
# so that worker subprocesses inherit single-threaded BLAS.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

try:
    import optuna
except ImportError:
    print("Error: optuna not installed. Run: pip install optuna", file=sys.stderr)
    sys.exit(1)

from image_metrics import analyse_all, load_grey


# ---------------------------------------------------------------------------
# Scoring (Optuna-specific weighting)
# ---------------------------------------------------------------------------

def composite_score(metrics: dict) -> float:
    """Weighted score (higher = better)."""
    return (
        +2.0 * metrics["p90_gradient"]
        + 4.0 * metrics["hf_rms_edges"]
        - 25.0 * metrics["cb_fraction_of_hf"]
        - 2.5 * abs(metrics["cb_at_edges"])
        - 2.0 * metrics["flat_noise_std"]
        - 100.0 * metrics["nyquist_pct"]
        - 1.0 * metrics["zipper_rms"]
    )


# ---------------------------------------------------------------------------
# Raw-mono runner
# ---------------------------------------------------------------------------

def find_raw_mono() -> str:
    """Find the raw-mono binary."""
    candidates = [
        Path(__file__).resolve().parent.parent / "build" / "raw-mono",
        Path("build/raw-mono"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    raise FileNotFoundError(
        "Cannot find raw-mono binary. Build first: cmake --build build")


def run_raw_mono(binary: str, raw_path: str, out_path: str,
                 fusion: str, extra_args: list[str] | None = None) -> bool:
    """Run raw-mono and return True on success."""
    cmd = [binary, "--fusion", fusion, "--jpeg", "-o", out_path, "-q"]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(raw_path)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(f"  raw-mono failed: {result.stderr[:200]}", file=sys.stderr)
        return False
    return True


def collect_raw_files(raw_dir: str) -> list[Path]:
    """Find RAW files in directory."""
    extensions = {".cr2", ".cr3", ".nef", ".arw", ".orf", ".raf",
                  ".rw2", ".dng", ".pef", ".srw"}
    d = Path(raw_dir)
    if not d.is_dir():
        print(f"Error: {raw_dir} is not a directory", file=sys.stderr)
        sys.exit(1)
    files = [f for f in sorted(d.iterdir())
             if f.suffix.lower() in extensions]
    if not files:
        print(f"Error: no RAW files found in {raw_dir}", file=sys.stderr)
        sys.exit(1)
    return files


# ---------------------------------------------------------------------------
# Parallel per-image worker
# ---------------------------------------------------------------------------

def _trial_image_worker(binary, raw_path, out_path, fusion, extra_args):
    """Run raw-mono on one image and return analyse_all() metrics, or None."""
    ok = run_raw_mono(binary, raw_path, out_path, fusion, extra_args)
    if not ok:
        return None
    arr = load_grey(Path(out_path))
    return analyse_all(arr)


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

class NativeOptimizer:
    def __init__(self, binary: str, raw_files: list[Path], work_dir: str):
        self.binary = binary
        self.raw_files = raw_files
        self.work_dir = Path(work_dir)
        self.baseline_dir = self.work_dir / "baseline"
        self.baseline_dir.mkdir(exist_ok=True)
        self.baseline_metrics: dict[str, dict] = {}
        self.baseline_scores: dict[str, float] = {}

    def generate_baselines(self):
        """Run --fusion libraw once per image and cache metrics."""
        print(f"Generating libraw baselines for {len(self.raw_files)} images...")
        for raw_path in self.raw_files:
            name = raw_path.stem
            out_path = str(self.baseline_dir / f"{name}_libraw.jpg")
            if not Path(out_path).exists():
                ok = run_raw_mono(self.binary, str(raw_path), out_path,
                                  "libraw")
                if not ok:
                    print(f"  Warning: baseline failed for {name}",
                          file=sys.stderr)
                    continue

            arr = load_grey(Path(out_path))
            metrics = analyse_all(arr)
            score = composite_score(metrics)
            self.baseline_metrics[name] = metrics
            self.baseline_scores[name] = score
            print(f"  {name}: score={score:.2f}  "
                  f"(p90={metrics['p90_gradient']:.2f}, "
                  f"cb={metrics['cb_fraction_of_hf']:.4f}, "
                  f"nyq={metrics['nyquist_pct']:.6f}, "
                  f"zip={metrics['zipper_frac']:.3f}/{metrics['zipper_rms']:.2f})")

        if not self.baseline_scores:
            print("Error: no baselines generated", file=sys.stderr)
            sys.exit(1)
        avg = sum(self.baseline_scores.values()) / len(self.baseline_scores)
        print(f"\nLibraw baseline average score: {avg:.2f}\n")

    def __call__(self, trial: optuna.Trial) -> float:
        # Suggest parameters
        arthresh = trial.suggest_float("arthresh", 0.3, 1.5)
        homo_eps = trial.suggest_float("homo_eps", 0.02, 0.3)
        fusion_lo = trial.suggest_float("fusion_lo", 0.01, 0.15)
        fusion_hi = trial.suggest_float("fusion_hi", 0.10, 0.50)
        notch_strength = trial.suggest_float("notch_strength", 0.0, 1.0)
        lum_weight_r = trial.suggest_float("lum_weight_r", 0.10, 0.40)
        lum_weight_b = trial.suggest_float("lum_weight_b", 0.02, 0.20)
        xtalk_correct = trial.suggest_categorical("xtalk_correct", [True, False])
        xtalk_strength = trial.suggest_float("xtalk_strength", 0.3, 2.0)
        xtalk_edge_thresh = trial.suggest_float("xtalk_edge_thresh", 0.05, 0.5)
        refine_iters = trial.suggest_int("refine_iters", 0, 3)
        cd_sharpness = trial.suggest_float("cd_sharpness", 0.0, 2.0)
        edge_gamma = trial.suggest_float("edge_gamma", 0.3, 2.5)
        nyquist_thresh = trial.suggest_float("nyquist_thresh", 0.1, 1.5)
        lpf_spread = trial.suggest_float("lpf_spread", 0.2, 2.0)
        zipper_strength = trial.suggest_float("zipper_strength", 0.0, 1.0)
        zipper_threshold = trial.suggest_float("zipper_threshold", 0.001, 0.05)
        zipper_iters = trial.suggest_int("zipper_iters", 1, 3)

        # Ensure R+B < 1.0
        if lum_weight_r + lum_weight_b >= 0.99:
            return float("-inf")

        # Build CLI args
        extra = [
            "--arthresh", f"{arthresh:.4f}",
            "--homo-eps", f"{homo_eps:.4f}",
            "--fusion-lo", f"{fusion_lo:.4f}",
            "--fusion-hi", f"{fusion_hi:.4f}",
            "--notch-strength", f"{notch_strength:.4f}",
            "--lum-weights", f"{lum_weight_r:.4f},{lum_weight_b:.4f}",
            "--refine-iters", str(refine_iters),
            "--xtalk-strength", f"{xtalk_strength:.4f}",
            "--xtalk-edge-thresh", f"{xtalk_edge_thresh:.4f}",
            "--cd-sharpness", f"{cd_sharpness:.4f}",
            "--edge-gamma", f"{edge_gamma:.4f}",
            "--nyquist-thresh", f"{nyquist_thresh:.4f}",
            "--lpf-spread", f"{lpf_spread:.4f}",
            "--zipper-strength", f"{zipper_strength:.4f}",
            "--zipper-threshold", f"{zipper_threshold:.4f}",
            "--zipper-iters", str(zipper_iters),
        ]
        if xtalk_correct:
            extra.append("--xtalk-correct")
        else:
            extra.append("--no-xtalk-correct")

        trial_dir = self.work_dir / f"trial_{trial.number}"
        trial_dir.mkdir(exist_ok=True)

        # Build work items for parallel execution
        work_items = []
        for raw_path in self.raw_files:
            name = raw_path.stem
            if name not in self.baseline_scores:
                continue
            out_path = str(trial_dir / f"{name}_native.jpg")
            work_items.append((name, str(raw_path), out_path))

        if not work_items:
            return float("-inf")

        # Run all images in parallel
        scores = []
        workers = min(len(work_items), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                name: pool.submit(_trial_image_worker, self.binary,
                                  raw_path, out_path, "native", extra)
                for name, raw_path, out_path in work_items
            }
            for name, fut in futures.items():
                metrics = fut.result()
                if metrics is None:
                    shutil.rmtree(trial_dir, ignore_errors=True)
                    return float("-inf")
                scores.append(composite_score(metrics))

        avg_score = sum(scores) / len(scores)

        # Clean up trial outputs to save disk
        shutil.rmtree(trial_dir, ignore_errors=True)

        return avg_score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Optuna optimisation for native demosaic parameters")
    parser.add_argument("--n-trials", type=int, default=100,
                        help="Number of Optuna trials (default: 100)")
    parser.add_argument("--raw-dir", type=str, default=None,
                        help="Directory containing test RAW files")
    parser.add_argument("--study-name", type=str, default="native_demosaic",
                        help="Optuna study name")
    parser.add_argument("--sampler", type=str, default="tpe",
                        choices=["tpe", "cmaes"],
                        help="Sampler: tpe (default) or cmaes")
    parser.add_argument("--n-startup-trials", type=int, default=None,
                        help="Random trials before sampler kicks in "
                             "(default: 10 for tpe, 5*n_params for cmaes)")
    args = parser.parse_args()

    # Find raw-mono binary
    binary = find_raw_mono()
    print(f"Using binary: {binary}")

    # Find test RAW files
    if args.raw_dir:
        raw_files = collect_raw_files(args.raw_dir)
    else:
        # Try common locations
        candidates = [
            Path("test/samples"),
            Path.home() / "Pictures" / "raw_test",
        ]
        raw_files = []
        for d in candidates:
            if d.is_dir():
                raw_files = collect_raw_files(str(d))
                if raw_files:
                    break
        if not raw_files:
            print("Error: no RAW files found. Use --raw-dir to specify.",
                  file=sys.stderr)
            sys.exit(1)

    print(f"Test images: {len(raw_files)}")
    for f in raw_files:
        print(f"  {f.name}")

    # Set up work directory
    work_dir = tempfile.mkdtemp(prefix="optuna_native_")
    print(f"Work directory: {work_dir}")

    # Set up sampler
    n_params = 18  # number of suggested parameters in __call__
    if args.sampler == "cmaes":
        n_startup = args.n_startup_trials if args.n_startup_trials is not None else 5 * n_params
        sampler = optuna.samplers.CmaEsSampler(
            n_startup_trials=n_startup,
            warn_independent_sampling=False,  # categorical/int params fall back to random
        )
        pruner = optuna.pruners.NopPruner()  # CMA-ES doesn't support pruning
        print(f"Sampler: CMA-ES (n_startup_trials={n_startup})")
    else:
        n_startup = args.n_startup_trials if args.n_startup_trials is not None else 10
        sampler = optuna.samplers.TPESampler(n_startup_trials=n_startup)
        pruner = optuna.pruners.MedianPruner(n_warmup_steps=1)
        print(f"Sampler: TPE (n_startup_trials={n_startup})")

    # Set up Optuna study with SQLite storage for resume
    db_path = Path(__file__).resolve().parent / "optuna_study.db"
    storage = f"sqlite:///{db_path}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )

    optimizer = NativeOptimizer(binary, raw_files, work_dir)
    optimizer.generate_baselines()

    print(f"\nStarting optimisation ({args.n_trials} trials)...")
    print(f"Study stored at: {db_path}\n")

    study.optimize(optimizer, n_trials=args.n_trials, n_jobs=1)

    # Report results
    print("\n" + "=" * 70)
    print("OPTIMISATION COMPLETE")
    print("=" * 70)

    best = study.best_trial
    print(f"\nBest trial: #{best.number}")
    print(f"Best score: {best.value:.2f}")

    baseline_avg = sum(optimizer.baseline_scores.values()) / len(optimizer.baseline_scores)
    delta = best.value - baseline_avg
    print(f"Libraw baseline: {baseline_avg:.2f}")
    print(f"Delta (native - libraw): {delta:+.2f}")
    if delta > 0:
        print(">>> Native SURPASSES libraw! <<<")
    else:
        print(f">>> Native trails libraw by {-delta:.2f} <<<")

    print(f"\nBest parameters:")
    for k, v in sorted(best.params.items()):
        print(f"  {k}: {v}")

    # Print as CLI flags
    p = best.params
    print(f"\nCLI flags:")
    flags = [
        f"--fusion native",
        f"--arthresh {p['arthresh']:.4f}",
        f"--homo-eps {p['homo_eps']:.4f}",
        f"--fusion-lo {p['fusion_lo']:.4f}",
        f"--fusion-hi {p['fusion_hi']:.4f}",
        f"--notch-strength {p['notch_strength']:.4f}",
        f"--lum-weights {p['lum_weight_r']:.4f},{p['lum_weight_b']:.4f}",
        f"--refine-iters {p['refine_iters']}",
        f"--xtalk-strength {p['xtalk_strength']:.4f}",
        f"--xtalk-edge-thresh {p['xtalk_edge_thresh']:.4f}",
        f"--cd-sharpness {p['cd_sharpness']:.4f}",
        f"--edge-gamma {p['edge_gamma']:.4f}",
        f"--nyquist-thresh {p['nyquist_thresh']:.4f}",
        f"--lpf-spread {p['lpf_spread']:.4f}",
        f"--zipper-strength {p['zipper_strength']:.4f}",
        f"--zipper-threshold {p['zipper_threshold']:.4f}",
        f"--zipper-iters {p['zipper_iters']}",
    ]
    if p["xtalk_correct"]:
        flags.append("--xtalk-correct")
    print("  " + " \\\n    ".join(flags))


if __name__ == "__main__":
    main()
