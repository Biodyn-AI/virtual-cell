from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_rna_study_holdout import study_means, choose_dynamic


def test_many_conditions_do_not_count_as_independent_studies_or_leak_test_values():
    rows=[{'study':s,'model_mae':m,'constant_mae':c} for s,m,c in
          [('A',1,3),('A',3,1),('B',0,2),('C',0,5)]]
    grouped=study_means(rows)
    assert grouped['A']['gain']==pytest.approx(0.)
    assert not choose_dynamic(grouped,'C')
    assert choose_dynamic(grouped,'A')
    grouped['C']['gain']=1000.
    assert not choose_dynamic(grouped,'C')
