"""Small direct checks for the response-free human evidence atlas."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import sparse
from vhcell.systems_atlas import (hierarchy, binary, signed, representatives, shuffled, peer_mean,
                                 reaction_bindings, basal_values, unique_index)


def test_hierarchy_multilevel_multiple_parents_and_missing_leaf():
    ids=['a','b','c','d']
    edges=[('a','b'),('a','c'),('b','c'),('b','d')]
    members={'a':{'A','B','C'},'b':{'A','C'},'c':{'C'}}
    h,short,long=hierarchy(ids,edges,members)
    np.testing.assert_array_equal(short,[0,1,1,2])
    np.testing.assert_array_equal(long,[0,1,2,2])
    assert h[0,1]==1 and h[1,0]==0 and h.nnz==4
    for new in [edges+[('d','a')],edges+[('b','q')],edges+[edges[0]]]:
        with pytest.raises(ValueError):
            hierarchy(ids,new,members)
    with pytest.raises(ValueError):
        hierarchy(ids,edges,members|{'c':{'B'}})


def test_binary_and_signed_assembly():
    m=binary([(0,2),(0,2),(2,0)],(3,4))
    assert m.nnz==2 and m[0,2]==1 and m.shape==(3,4)
    a=signed(['A','B','C'],{('A','B'):-.5,('B','C'):1.})
    assert a[1,0]==-.5 and a[2,1]==1 and a[0,1]==0
    with pytest.raises(ValueError):
        signed(['B','A'],{('A','X'):1.})
    assert unique_index([('A',0),('A',1),('B',2),('B',2),('',1)])=={'B':2}


def test_incomplete_rule_and_exact_identifier_agreement():
    model=SimpleNamespace(gene_symbols={'e1':'A','e2':'B','e3':'P','e4':'Y'},
            rules=(('and',('e1',('or',('e1','e2')))),('and',('e1','e3')),'e4',None),
            reaction_ids=['z','a','m','n'])
    views,status,table=reaction_bindings(model,['A','B','C','Y'],['e1','e2','e3','e5'])
    np.testing.assert_array_equal(status,[True,False,False,False])
    assert views['gpr'].nnz==3 and views['gpr'][0,1]==1
    assert views['gpr_ensembl'][2,1]==1 and views['gpr_symbol'][3,2]==1
    assert table[0]['both']==0 and table[2]['both']==-1
    assert table[3]['symbol_index']==3


def test_repeated_columns_and_control_degree_preservation():
    raw=np.array([[1,1,0,1,0,1],[1,1,0,0,0,1],[0,0,1,0,0,0],[0,0,1,0,0,0]])
    b=sparse.csr_matrix(raw)
    first,selected=representatives(b,np.array([False,True,True,True,False,True]))
    np.testing.assert_array_equal(first,[-1,1,2,3,-1,1])
    np.testing.assert_array_equal(selected,[False,True,True,False,False,False])
    rng=np.random.default_rng(411)
    m=sparse.csr_matrix((rng.random((400,30))<.2).astype(float))
    modeled=np.arange(400)%2==1
    used=np.arange(30)%3==1
    control,order=shuffled(m,modeled,used,622)
    np.testing.assert_array_equal(np.sort(order),np.arange(400))
    np.testing.assert_array_equal(control.toarray(),m[order].toarray())
    np.testing.assert_array_equal(modeled,modeled[order])
    for mask in (used,np.ones(30,bool)):
        np.testing.assert_array_equal(control[:,mask].getnnz(1),m[:,mask].getnnz(1))
        np.testing.assert_array_equal(control[:,mask].getnnz(0),m[:,mask].getnnz(0))
    assert (control!=m).nnz>100


def test_peer_mean_matches_direct_enumeration():
    raw=np.array([[1,1,0,0],[1,0,1,0],[1,1,0,0],[0,0,1,0],[0,0,0,1]])
    x=np.arange(10,dtype=float).reshape(5,2)
    x[1]=np.nan
    active=np.array([True,False,True,True,True])
    b=sparse.csr_matrix(raw)
    v,n=peer_mean(b,x,active)
    for i in range(len(x)):
        w=np.zeros(len(x))
        for j in np.flatnonzero(raw[i]):
            members=[g for g in np.flatnonzero(raw[:,j]) if g!=i and active[g]]
            if members:
                w[members]+=1/(raw[:,j].sum()-1)
        assert np.isclose(n[i],w.sum())
        if w.sum():
            np.testing.assert_allclose(v[i],w@np.nan_to_num(x)/w.sum())
        else:
            assert np.isnan(v[i]).all()
    changed=x.copy()
    changed[0]=[100.,-300.]
    np.testing.assert_allclose(peer_mean(b,changed,active)[0][0],v[0])
    np.testing.assert_allclose(peer_mean(b,x[:,0],active)[0],v[:,0],equal_nan=True)
    with pytest.raises(ValueError):
        peer_mean(b,x,np.ones(5,bool))
    with pytest.raises(ValueError):
        peer_mean(b*2,x,active)


def test_basal_evidence_zero_duplicates_and_ids():
    cat={'A':('a',{'p1'}),'B':('b',{'p2'}),'C':('c',{'p3'}),'D':('d',{'p4'})}
    rna=[('a','A','0'),('b','B','2'),('c','C','9'),('e','C','8'),('x','D','7')]
    protein=[('p1-2','A','2'),('p3','B','6'),('p3','C','0'),('p4','D','3')]
    np.testing.assert_array_equal(basal_values(rna,cat,False),[0,2,np.nan,np.nan])
    np.testing.assert_array_equal(basal_values(protein,cat,True),[2,np.nan,np.nan,3])
    with pytest.raises(ValueError):
        basal_values([('a','A','-3')],cat,False)
