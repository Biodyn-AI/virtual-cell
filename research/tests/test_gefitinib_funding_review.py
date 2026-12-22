from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_gefitinib_funding import compare_landmarks


def test_matches_enrolled_dose_gene_and_clocks():
    f={'forecasts':{'3':{'0.1':{'log2_vs_untreated':{'MYC':{'dose_mixture':.25}}}}}}
    r={'minutes':[0.,180.],'dose_response':{'0.1':{'rna_log2_vs_vehicle':{'MYC':[0.,.25]}}}}
    assert compare_landmarks(r,f)==(1,0.)
    r['minutes'][1]=181.
    with pytest.raises(ValueError):
        compare_landmarks(r,f)
