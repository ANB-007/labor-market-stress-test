"""Top-level replication runner forwarding CLI flags to src/lmss/run_all.py."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    target = ROOT / "src" / "lmss" / "run_all.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
