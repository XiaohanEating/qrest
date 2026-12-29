"""Use the packaged source and the legacy controlled drivers during test collection."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CONTROLLED = HERE / "controlled"
for directory in (HERE.parents[1] / "src", HERE, CONTROLLED, CONTROLLED / "matched",
                  CONTROLLED / "transitive"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
