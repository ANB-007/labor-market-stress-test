"""One-command reproducible runner for the revised three-stage LMSS pipeline.

Usage:
    .venv/bin/python src/lmss/run_all.py
    .venv/bin/python src/lmss/run_all.py --skip-stage2 --with-figures
    .venv/bin/python src/lmss/run_all.py --mode public-smoke
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent


def run_step(name: str, script: Path, extra_args: list[str] | None = None, env: dict[str, str] | None = None) -> None:
    cmd = [sys.executable, str(script), *(extra_args or [])]
    print(f"\n{'=' * 72}\nRunning {name}: {script.relative_to(ROOT)}\n{'=' * 72}")
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"[DONE] {name} completed in {dt:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the revised three-stage LMSS pipeline.")
    parser.add_argument(
        "--mode",
        choices=["full", "public-smoke"],
        default="full",
        help="Execution mode: full (licensed Lightcast data) or public-smoke (synthetic stubs).",
    )
    parser.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Reuse cached Stage 2 Lightcast transition matrices if already built.",
    )
    parser.add_argument(
        "--with-figures",
        action="store_true",
        help="Also rebuild publication figures into outputs/lmss/figures/.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure generation (default unless --with-figures is passed).",
    )
    parser.add_argument(
        "--all-figures",
        action="store_true",
        help="Build all 9 figures (4 active manuscript + 5 supplementary) when generating figures.",
    )
    args = parser.parse_args()

    env = dict(os.environ)
    env["LMSS_MODE"] = args.mode
    if args.mode == "public-smoke":
        print("\n[MODE] Running in public-smoke verification mode (synthetic Lightcast stubs).")

    stage2_npz = ROOT / "outputs" / "lmss" / "stage2" / "stage2_routes.npz"
    run_step("Stage 1: Exposure Cleaning & Realization", SCRIPT_DIR / "stage1_displacement.py", env=env)
    if args.skip_stage2 and stage2_npz.exists():
        print(f"\n[SKIP] Stage 2 cached at {stage2_npz.relative_to(ROOT)}")
    else:
        run_step("Stage 2: Lightcast EB-PPML Transitions", SCRIPT_DIR / "stage2_transitions.py", env=env)
    run_step("Stage 3: Local Hat-Algebra DMP Absorption", SCRIPT_DIR / "stage3_absorption.py", env=env)
    run_step("Stage 4: Out-of-Sample Validation & Manning Benchmark", SCRIPT_DIR / "stage4_validation_and_manning.py", env=env)
    run_step("Stage 4b: WIOA Shortlist Coverage Benchmark", SCRIPT_DIR / "stage4b_wioa_shortlist_benchmark.py", env=env)
    run_step("Stage 4c: Multi-Year Lightcast Gap-Worker Validation", SCRIPT_DIR / "stage4c_lightcast_2023_2025_validation.py", env=env)
    run_step("Stage 5: Distributional Liquid-Wealth Audit", SCRIPT_DIR / "stage5_distributional_wealth_audit.py", env=env)
    run_step("Referee Robustness & Appendix Suite", SCRIPT_DIR / "referee_robustness_checks.py", env=env)

    do_figures = (args.with_figures or args.all_figures) and not args.no_figures
    if do_figures:
        fig_args = ["--all-figures"] if args.all_figures else []
        run_step("Figures: Publication Exhibits", SCRIPT_DIR / "build_figures.py", extra_args=fig_args, env=env)

    audit_args = ["--public-smoke"] if args.mode == "public-smoke" else []
    run_step("Independent Mathematical Audit", SCRIPT_DIR / "independent_audit.py", extra_args=audit_args, env=env)
    print("\nAll revised LMSS stages, referee checks, and independent audit completed successfully.")


if __name__ == "__main__":
    main()
