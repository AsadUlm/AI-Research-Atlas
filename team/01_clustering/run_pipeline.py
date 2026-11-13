"""Entry point for the K-Means pipeline. Run from the repository root:

    python team/01_clustering/run_pipeline.py --mode quick
    python team/01_clustering/run_pipeline.py --mode full
    python team/01_clustering/run_pipeline.py --mode full --stage figures
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from atlas_kmeans.pipeline import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
