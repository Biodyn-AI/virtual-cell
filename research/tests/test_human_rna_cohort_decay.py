from pathlib import Path
import math
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_human_rna_cohort_decay import calibrate_gene, spike_ratio


def test_equal_rates_across_independent_standards_and_replicates():
    samples=[{'nMap_IVT_AGP23':4,'nMap_IVT_OBF5':8,'spike_ng_each':1}]*4
    expected=calibrate_gene([100,100,25,25],samples,120)
    assert expected['eligible_for_edit']
    assert expected['empirical_half_min']==pytest.approx(60.)
    assert expected['rate_multiplier']['shrunk']==pytest.approx(math.sqrt(2))
    assert expected['rate_multiplier']['full']==pytest.approx(2)


def test_increasing_label_and_inconsistent_replicates_are_excluded():
    metadata=[{'nMap_IVT_AGP23':4,'nMap_IVT_OBF5':8,'spike_ng_each':1}]*4
    assert not calibrate_gene([100,100,110,20],metadata,120)['eligible_for_edit']
    assert not calibrate_gene([100,100,10,95],metadata,120)['eligible_for_edit']
    assert not calibrate_gene([100,100,1,1],metadata,120)['eligible_for_edit']


def test_spike_mass_changes_apply_before_pooled_ratios():
    samples=[{'spike_ng_each':1,'s':50},{'spike_ng_each':1,'s':100},
             {'spike_ng_each':.25,'s':25},{'spike_ng_each':.25,'s':50}]
    pooled,individual=spike_ratio([100,100,100,100],samples,'s')
    assert pooled==pytest.approx(.5) and individual==pytest.approx([.5,.5])
