from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_flat_rna_candidate import history_summary


def test_replay_uses_the_original_eligible_panel_and_excludes_missing_empirical_from_paired_scores():
    observed = {'a':{'observed_log2':[0.,.5]},'b':{'observed_log2':[0.,1.]}}
    models = {'candidate':{'a':{'rna_fold':[1.,1.]},'b':{'rna_fold':[1.,2.]}},
              'parent':{'a':{'rna_fold':[1.,1.]},'b':{'rna_fold':[1.,1.]}},
              'empirical':{'a':{'rna_fold':[1.,2.]},'b':{'rna_fold':None}}}
    replay = history_summary(['a','b'],observed,models)
    assert replay['all_measured']['mae']['candidate'] == pytest.approx(.25)
    assert replay['empirical_overlap']['genes'] == ['a']
    assert replay['empirical_overlap']['mae']['empirical'] == .5
