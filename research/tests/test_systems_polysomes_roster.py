import numpy as np
import pytest
from scripts import systems_polysomes_roster as model


def fixtures():
    genes=np.array(["AA","BB","CC"])
    te=np.ones((2,3,len(genes)))
    te[:,:,0]=np.nan
    te[0,2,1]=np.nan
    diag=dict(support=np.array([False,True,True]),lengths=np.array([1.,2.,4.]),
              d=np.array([np.nan,1.,2.]),loading=np.array([1.,3.,5.]),latent=np.arange(3.))
    names=np.array(["trees","ridge","misc","center_author_te","occupancy","center_te",
                    "center_rna","center_footprint"])
    packet=dict(names=names,predictions=np.arange(len(names)*3.).reshape(len(names),3,1),
                genes=genes,minutes=np.array([40]))
    src=dict(genes=genes,minutes=np.array([30,60,90]),arms=np.array(["PBS","EGF"]),
             replicates=np.array(["A","B"]),te_by_rep=te)
    return genes,src,diag,packet


def test_order_and_missing_evidence():
    genes,src,diag,p=fixtures()
    bio=model.features(genes,src,diag,p)
    np.testing.assert_equal(bio[:,:4],[[0,0,0,0],[1,0,1,1],[1,1,2,2]])
    np.testing.assert_equal(bio[:,6:],p["predictions"][[4,6,7,5,3,1,0],:,0].T)
    assert bio.shape==(3,13) and bio.dtype==np.float64


@pytest.mark.parametrize("change",["genes","labels","minutes","support","length"])
def test_identity_and_column_failures(change):
    genes,src,diag,p=fixtures()
    if change=="genes":
        src["genes"]=genes[::-1]
    elif change=="labels":
        p["names"][1]=p["names"][0]
    elif change=="minutes":
        p["minutes"][0]=60
    elif change=="support":
        diag["support"][0]=True
    else:
        diag["lengths"][0]=0
    with pytest.raises(ValueError):
        model.features(genes,src,diag,p)


def test_primary_has_no_source_availability_filter():
    genes,src,diag,p=fixtures()
    technical=dict(genes=genes,count=np.array([2,0,2]))
    masks=model.cohorts(genes,technical,dict(genes=genes,count=np.array([1,1,0])))
    np.testing.assert_array_equal(masks["common"],[True,False,False])
    assert not model.features(genes,src,diag,p)[0,0]
    with pytest.raises(ValueError):
        model.cohorts(genes,technical,dict(genes=genes[::-1],count=np.ones(3,int)))
