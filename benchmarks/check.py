"""Explicit list of numerical tests that require neither files nor network services."""

import subprocess
import sys
from pathlib import Path

SUITES = (
    "architecture",
    "cell",
    "pause",
    "promoters",
    "proteostasis",
    "regulation",
    "site_cell",
    "site_kinetics",
    "stability",
    "translation_cell",
)

if __name__ == "__main__":
    paths = [f"research/tests/test_systems_{name}.py" for name in SUITES]
    sys.exit(
        subprocess.call(
            [sys.executable, "-m", "pytest", "-q", *paths],
            cwd=Path(__file__).resolve().parents[1],
        )
    )
