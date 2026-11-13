"""Entry point for the Phase 2.1 audit experiments. Run from the repository root:

    python team/01_clustering/run_advanced.py --mode quick      # smoke test on the 5k sample
    python team/01_clustering/run_advanced.py                   # full: fits, then analysis
    python team/01_clustering/run_advanced.py --stage analyze   # tables and figures only

Requires the baseline pipeline outputs (run_pipeline.py) for the same mode.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from atlas_kmeans.advanced import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
