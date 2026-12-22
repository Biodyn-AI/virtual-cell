"""Study 720. All tests are synthetic."""
from io import StringIO
import numpy as np
import pytest

from scripts import systems_late_rna as late


def sample_row(probe,values):
    return probe+"\t"+"\t".join(map(str,values))+"\n"


def example(second=None):
    labels = [str(x)+"hr treatment" if x else "untreated control" for x in (0,1,4,8,13,18,24)]
    titles = [f"{clock}, rep{i}" for clock in labels for i in [1,2,3]]
    ids = [f"GSM{i}" for i in range(392159,392180)]
    return ("!Series_geo_accession\tGSE15668\n"+sample_row("!Sample_title",titles)
            +sample_row("!Sample_geo_accession",ids)+"!series_matrix_table_begin\n"
            +sample_row("ID_REF",ids)+sample_row("a",np.arange(21))
            +sample_row("b",second if second is not None else np.arange(21)**2)
            +"!series_matrix_table_end\n")


def test_late_columns_are_outside_selected_numeric_subset():
    raw=example([*range(12),*(["unreadable"]*9)])
    genes=np.array(["A","B","C"])
    mapping={"a":"A","b":"B"}
    direct,x=late.early(StringIO(raw),mapping,genes)
    np.testing.assert_equal(direct[:2],[[3.,6.,9.]]*2)
    assert np.isnan(x[:,2]).all()
    y=late.future(StringIO(raw),mapping,genes[:1])
    np.testing.assert_equal(y[:,0],np.array([[12.,15.,18.]]*3))
    with pytest.raises(ValueError):
        late.future(StringIO(raw),mapping,genes[:2])
    with pytest.raises(ValueError):
        late.early(StringIO(raw.replace("8hr treatment","3hr treatment")),mapping,genes)


def test_disjoint_references():
    x=np.arange(21.)**2
    genes=np.array(["A","B"])
    mapping={"a":"A","b":"B"}
    _,a=late.early(StringIO(example(x)),mapping,genes)
    y=late.future(StringIO(example(x)),mapping,genes)
    x[1]+=8.
    _,b=late.early(StringIO(example(x)),mapping,genes)
    v=late.future(StringIO(example(x)),mapping,genes)
    np.testing.assert_array_equal(a[1],b[1])
    assert np.all(a[0,1]!=b[0,1])
    np.testing.assert_allclose(v[1,1],y[1,1]-8.)
    np.testing.assert_array_equal(v[0],y[0])


def fake(n=32):
    rng=np.random.default_rng(42)
    def packet(width,at):
        return dict(log2fc=rng.normal(size=(width,n,len(set(at))-1)),minutes=np.asarray(at),
                    counts=rng.uniform(size=(width,n,len(at))),depth=np.ones(len(at)),
                    length=np.ones((width,n)))
    pair={k:rng.uniform(size=(4,n,7)) for k in ("log2fc","variance","mad")}
    pair.update(baseline=rng.normal(size=(4,n)),retained=np.ones((4,n)))
    return (pair,packet(4,[0,0,20,20,60,60]),packet(1,[0,0,20,40,60,120,240]),
            rng.normal(size=(n,3)),rng.normal(size=(n,11)))


def test_current_and_future_exons_hidden_and_other_sources_causal():
    args=fake()
    before=late.features(*args,60)
    pair,pol,hist,waters,_=args
    for k in ("log2fc","variance","mad"):
        pair[k][0,:,3:]+=100
        pair[k][1:,:,4:]-=100
    hist["log2fc"][:,:,3:]+=10.
    waters[:,1:]*=20.
    after=late.features(*args,60)
    for k in before:
        np.testing.assert_array_equal(before[k],after[k])
    pair["log2fc"][0,:,2]+=1.
    assert not np.array_equal(before["E"],late.features(*args,60)["E"])


def test_genuinely_unavailable_gene_evidence_and_training_masks():
    args=fake()
    pair=args[0]
    for k in ("log2fc","variance","mad","baseline"):
        pair[k][0,0]=np.nan
    x=late.features(*args,60)
    assert np.isnan(x["E"][0]).all()
    y=np.ones((len(x["E"]),1))
    rows=np.arange(0,len(y),2)
    X,Y,Q=late.design(x,y[rows],rows,rows+1,None,True)
    assert np.isfinite(X).all() and len(X)==2*len(rows)==len(Y) and len(Q)==len(rows)
    assert np.max(abs(Y))==0.
    with pytest.raises(ValueError):
        late.design(x,y[rows],rows,rows,None,True)
    with pytest.raises(ValueError):
        late.design(x,y,rows,rows+1,None,True)


def test_late_repeats_keep_horizon_and_permutations_inside_fold():
    train=np.arange(16)
    test=np.arange(16,32)
    y=np.arange(48.).reshape(16,3)
    x=late.features(*fake(),1440)
    X,Y,Q=late.design(x,y,train,test,[13.,18.,24.],False)
    assert X.shape[0]==48 and X.shape[1]==Q.shape[1]
    np.testing.assert_allclose(Y.reshape(3,16),y.T-np.median(y,axis=0)[:,None])
    chromosome=np.arange(120)%7
    support=np.arange(120)%3==0
    p=late.shuffle(chromosome,support)
    assert (p!=np.arange(len(p))).any()
    np.testing.assert_equal(chromosome[p],chromosome)
    np.testing.assert_equal(support[p],support)


def test_no_interpolation_through_unavailable_evidence():
    issued=late.hold(np.array([[.4,.6,np.nan],[np.nan,.5,.9]]),[60,240,480])
    assert issued.shape==(16,2)
    assert not issued[:7].any()
    np.testing.assert_allclose(issued[7],[.4,0.])
    np.testing.assert_allclose(issued[-1],[.6,.9])


def test_augmentation_matches_each_block_and_keeps_late_masks():
    blocks={key:np.ones((14,1)) for key in ["E","I","N","W","A"]}
    train=np.arange(12)
    values=np.arange(36.).reshape(12,3)
    X,Y,Q=late.design(blocks,values,train,np.arange(12,14),[13,18,24],True)
    np.testing.assert_equal(Y[:36],Y[36:])
    np.testing.assert_equal(X[:36,-6:],0.)
    np.testing.assert_equal(Q[:,-6:],0.)
    patterns=np.array([[1,0,0,0,0,0],[1,1,0,0,0,0],[0,0,0,1,0,0],[1,1,0,1,0,0]])
    order=np.random.default_rng(720).permutation(train)
    np.testing.assert_equal(X[36+order,-6:],np.tile(patterns,(3,1)))
    np.testing.assert_equal(X[36:,-6:],np.tile(X[36:48,-6:],(3,1)))


def test_late_labels_can_change_only_late_outputs(monkeypatch):
    # An intentionally simple label-sensitive fit isolates the routing test.
    class MeanSquare:
        def fit(self,X,y):
            self.shift=(y*y).mean()
            return self

        def predict(self,X):
            return self.shift+X.sum(axis=1)
    monkeypatch.setattr(late,"resources",lambda:None)
    monkeypatch.setattr(late,"predictor",lambda _:MeanSquare())
    args=fake()
    train,test=np.arange(16),np.arange(16,32)
    singles=np.arange(112.).reshape(16,7)
    later=np.arange(48.).reshape(16,3)
    def run(y,order):
        return late.rotation(*args,train,test,singles,y,order)
    a=run(later,np.arange(32))
    b=run(later*2,np.arange(32))
    np.testing.assert_equal(a[:,:,:-1],b[:,:,:-1])
    assert np.all(a[0,:,-1]!=b[0,:,-1])
    j=late.FITTED.index("late_no_waters")
    np.testing.assert_equal(a[j],b[j])
    np.testing.assert_equal(a[j,:,-1],a[j,:,-2])
    with pytest.raises((AssertionError,IndexError)):
        run(later,np.arange(32)[::-1])

