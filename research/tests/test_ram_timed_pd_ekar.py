from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_ram_timed_pd_ekar import cell_summary


def test_late_three_consecutive_frames_can_recover_with_flat_late_median():
    vector=np.ones(190);vector[149:]=.2
    vector[173:176]=.7
    r=cell_summary(vector,4,0)
    assert abs(r['late_mid'])<1e-12 and abs(r['early_pre']+.8)<1e-12
    assert r['excursion_2'] is True
    vector[174]=np.nan
    assert cell_summary(vector,4,0)['excursion_2'] is False


def test_missing_windows_and_non_decreased_cells_have_distinct_denominators():
    vector=np.ones(190)
    assert cell_summary(vector,4,0)['excursion_2'] is None
    vector[151:159]=np.nan
    assert cell_summary(vector,4,0) is None
