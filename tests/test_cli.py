import json
import subprocess
import sys
from pathlib import Path


def test_cli_works_away_from_project_root(tmp_path):
    example = Path(__file__).parents[1] / "examples" / "circuit.json"
    call = subprocess.run(
        [sys.executable, "-m", "vhcell.cli", str(example)],
        check=True,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    output = json.loads(call.stdout)
    assert len(output["genes"]) == 3
    assert output["minutes"][-1] == 180
