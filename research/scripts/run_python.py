#!/usr/bin/env python3
"""Launch this environment with its own native-library path and one BLAS thread.

Some standalone uv Python builds need an explicit libpython path for RoadRunner.
This affects only the child process; no system libraries or shell config change.
"""

import os
from pathlib import Path
import sys


if len(sys.argv) < 2:
    raise SystemExit("Usage: .venv/bin/python scripts/run_python.py <Python arguments>")
environment = os.environ.copy()
library_directory = str(Path(sys.base_prefix) / "lib")
if sys.platform.startswith("linux"):
    existing = environment.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = library_directory + (":" + existing if existing else "")
environment["OPENBLAS_NUM_THREADS"] = "1"
environment["OMP_NUM_THREADS"] = "1"
os.execve(sys.executable, [sys.executable, *sys.argv[1:]], environment)
