from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from review_lincs_level3 import observations, summarize_panel


def test_each_drug_well_uses_its_own_plate_vehicles_before_replicate_median():
    plates={'A':{'hours':3,'drug':{'1.0':'A:d'},'DMSO':['A:c1','A:c2','A:c3']},
            'B':{'hours':3,'drug':{'1.0':'B:d'},'DMSO':['B:c1','B:c2','B:c3']}}
    wells={'1':{'A:c1':5.,'A:c2':6.,'A:c3':20.,'A:d':8.,'B:c1':1.,'B:c2':4.,'B:c3':5.,'B:d':10.}}
    combined,counts=observations({'gene_to_entrez':{'G':'1'},'hours':[3],'doses_uM':[1.],'plates':plates},wells,set())
    assert combined['G'][3,1.]==4.
    assert counts['3:1.0']=={'A':3,'B':3}
    masked,n=observations({'gene_to_entrez':{'G':'1'},'hours':[3],'doses_uM':[1.],'plates':plates},wells,{'A:d','B:c1'})
    assert masked['G'][3,1.]==5.5 and n['3:1.0']=={'B':2}


def test_aggregate_errors_preserve_equal_gene_and_condition_weights():
    obs={'A':{(3,1.):1.,(3,2.):-1.},'B':{(3,1.):4.,(3,2.):0.}}
    predicted={'3':{str(d):{'log2_vs_untreated':{g:{'m':v,'constant':0.}
               for g,v in [('A',a),('B',b)]}} for d,a,b in [(1.,1.,3.),(2.,0.,2.)]}}
    s=summarize_panel(obs,predicted,['A','B'],[(3,1.),(3,2.)])
    assert s['mae']=={'constant':1.5,'m':1.}
    assert s['wins']['m']==2


def test_rejects_mismatched_gene_well_coverage():
    with pytest.raises(ValueError,match='Unequal'):
        observations({'gene_to_entrez':{'G':'1','H':'2'},'hours':[],'doses_uM':[],'plates':{}},
                     {'1':{'p:a':2.},'2':{}},set())
