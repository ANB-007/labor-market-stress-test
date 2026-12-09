"""Top-level CLI entrypoint dispatching to the active revised LMSS pipeline.

    .venv/bin/python -m src [--skip-stage2] [--with-figures]
    .venv/bin/python -m src --pipeline foundation

Default runs src/lmss/run_all.py. Pass --pipeline foundation to run
the upstream crosswalk and occupation-geography spine builder.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import runpy
import sys


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run the active revised LMSS pipeline or upstream foundation builder."
    )
    ap.add_argument(
        "--pipeline",
        choices=["lmss", "foundation"],
        default="lmss",
        help="Pipeline to run (default: lmss).",
    )
    args, rest = ap.parse_known_args()
    if args.pipeline == "lmss":
        runner = Path(__file__).resolve().parent / "lmss" / "run_all.py"
        sys.argv = [str(runner), *rest]
        runpy.run_path(str(runner), run_name="__main__")
        return
    sys.argv = ["src.foundation", *rest]
    runpy.run_module("src.foundation", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
