from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_flat_rna_coverage import summarize


def test_shared_plates_cannot_count_as_independent_replication():
    outcomes={'drug1':('plates',{'A':[.5,1.],'B':[.75,1.]}),'drug2':('plates',{'A':[.4,1.],'B':[1.1,1.]}),
              'egf':('separate',{'A':[.3,.8],'C':[.5,.5]})}
    report=summarize(['A','B','C'],outcomes)
    assert report['genes']['A']['independent_studies_with_a_win']==2
    assert report['genes']['B']['independent_studies_with_a_win']==1
    assert report['genes']['C']['independent_studies_with_a_win']==0
    assert report['genes']['B']['consistent_within_study']['plates'] is False
