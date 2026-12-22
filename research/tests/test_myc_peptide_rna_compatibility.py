from pathlib import Path
import sys

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_myc_peptide_rna import peptide_observer


def test_only_supported_transcripts_encoding_measured_peptide_bound_its_fold():
    arms={'PBS':['p1','p2'],'EGF':['e1','e2']}
    stocks={k:{'long':v,'short':90 if k.startswith('e') else 1,'uncertain':1} for k,v in zip(['p1','p2','e1','e2'],[3,3,6,6])}
    depth={k:{'long':30,'short':50,'uncertain':0} for k in stocks}
    panel=peptide_observer(['long','uncertain'],stocks,depth,arms,.8,20)
    assert panel['fixed_transcript_weights']['range']==[2.,2.]
    assert panel['fixed_transcript_weights']['in_bounds'] is False
    assert panel['proportional_to_all_encoding_rna']==pytest.approx(7/4)
    assert panel['eligible']==['long'] and len(panel['omit_one_per_arm'])==4
    assert peptide_observer([],stocks,depth,arms,.8,20)['proportional_to_all_encoding_rna'] is None
