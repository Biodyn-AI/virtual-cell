from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from smad_transfer_v2 import mapped, aggregate, normalized_counts


def test_transport_uses_ratio_in_linear_abundance_and_interpolates_baseline():
    times=np.array([4.,8.]); values=np.array([1.,2.]); source_k=np.array([.25,.5])
    assert np.isclose(mapped(times,values,source_k,4.,.125,True),np.log2(1.5))
    assert np.isclose(mapped(times,values,source_k,2.,.125,False),.5)
    assert np.isnan(mapped(times,values,source_k,17.,1.,True))
    assert mapped(times,values,source_k,0.,0.,True)==0


def test_agreement_and_no_evidence():
    x=np.array([[1.,-1.,np.nan],[1.,1.,np.nan]])
    prediction=aggregate(x,'steady',1.,2.)
    np.testing.assert_array_equal(prediction,[1,0,0])


def test_all_genes_contribute_to_library_size():
    m=np.array([[20,40],[10,20],[50,100.]])
    out=normalized_counts(m,'median')
    np.testing.assert_allclose(out[:,0],out[:,1])


def test_reject_ambiguous_gene_ids_and_compare_means_before_log():
    from smad_transfer_v2_score import rows_for_ids, describe
    assert rows_for_ids(["A","B"],["A.1","A.2","B.1"])=={"B":2}
    x=np.array([[1.,3.,2.,2.,6.,4.],[4.,4.,4.,4.,4.,4.]])
    predictions={"multilab_kinetic":np.array([1.,0.]),"unchanged":np.zeros(2)}
    scored=describe(x,0.,predictions,["g1","g2"])
    assert scored["methods"]["multilab_kinetic"]["mae"]==0
    assert scored["methods"]["unchanged"]["mae"]==.5
    assert scored["numbered_replicate_mae"]["other_two_repeats"]==[0.,0.,0.]
