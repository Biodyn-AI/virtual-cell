import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_glioma_acquire import require_frozen


def test_gate_rejects_empty_or_changed_forecasts_prior_to_downloading_screen(tmp_path):
    with pytest.raises(FileNotFoundError):require_frozen(tmp_path)
    (tmp_path/'global_seal.json').write_text('{"files":{"frozen":"0000"},"ids":["G1"]}')
    (tmp_path/'frozen').write_text('changed')
    with pytest.raises(ValueError):require_frozen(tmp_path)
