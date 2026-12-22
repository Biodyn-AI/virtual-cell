from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_pol2_rna_transfer import paired_forecast


def test_interpret_folds_at_the_actual_study_clock():
    run={'series':'GSE14987','rna_minutes':[0,120],'deprivation_hours':24,'bolus_nM':7.8,
         'models':{'erk_gene_gain':{'G':{'rna_fold':[1.,2.]}}},'all_state_precision':{'preparation':.1,'EGF':.3,'PBS':.1}}
    assert paired_forecast(run,'GSE14987',24,7.8,[0,120],True)=={'G':[0.,1.]}
    with pytest.raises(ValueError):
        paired_forecast(run,'GSE14987',24,7.8,[0,60],True)
    with pytest.raises(ValueError):
        paired_forecast(run,'GSE14987',24,7.8,[0,120],False)
