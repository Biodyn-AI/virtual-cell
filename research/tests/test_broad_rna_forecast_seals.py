"""Both rounds of preregistered, multi-profile predictions rebuild byte for byte."""
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("exon, receipt", [(False, "broad_rna_forecast_seals.txt"),
                                           (True, "broad_rna_exon_forecast_seals.txt")])
def test_input_hashes_match_the_preoutcome_seal(tmp_path, exon, receipt):
    args = [sys.executable, str(ROOT / "scripts/assemble_broad_rna_forecasts.py"), str(tmp_path)]
    subprocess.run(args + (["--exon"] if exon else []), check=True)
    for line in (ROOT / "results" / receipt).read_text().splitlines():
        cohort, digest = line.split()
        assert hashlib.sha256((tmp_path / f"{cohort}.json").read_bytes()).hexdigest() == digest
