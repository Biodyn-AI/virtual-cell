from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_adherent_transfer import expression_map

def test_exact_label_precedes_ambiguous_synonym_and_absent_genes_stay_unmapped():
    info=pd.DataFrame({'GeneID':[100,101],'Symbol':['X','Y'],'Synonyms':['SHARED|OLDX','SHARED|X']})
    features=[{'id':'100','label':'X'},{'id':'101','label':'Y'}]
    np.testing.assert_array_equal(expression_map(['X','OLDX','SHARED','NEVER'], features,info), [0,0,-1,-1])

def test_specialized_ensemble_uses_the_frozen_gene_strata_and_rejects_missing_experts():
    import pytest
    from organoid_adherent_shared import combine_frozen
    bank={'a':np.array([[1.,2.,3.]]),'b':np.array([[2.,4.,6.]])}
    blends={'0':{'a':.5,'b':.5},'1':{'b':1.}}
    np.testing.assert_allclose(combine_frozen(bank,blends,np.array([0,1,1])),[[1.5,4.,6.]])
    with pytest.raises(KeyError):
        combine_frozen({'a':bank['a']},blends,np.array([0,1,1]))
