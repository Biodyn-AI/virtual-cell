import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fresh_organoid_sanger_forests import pilot_gene,hash_panel


def test_any_pilot_identity_is_excluded_and_hash_panel_is_order_independent():
    assert pilot_gene('old',{'old':{'9','11'}},{'11'})
    assert not pilot_gene('other',{'other':{'9'}},{'11'})
    assert hash_panel(['9','11','22','33'],3)==hash_panel(['22','11','33','9'],3)
