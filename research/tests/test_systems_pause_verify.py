"""1022. Compare the independent replay to exhaustive miniature examples."""
import copy
import numpy as np
import pytest
from scripts import systems_pause_verify as v
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, contenders


def test_transit_and_pause_independent_solutions():
    assert max(v.mechanism().values())<1.e-10


@pytest.mark.parametrize('old',[298,367])
def test_registry_and_archived_order(old):
    names = [f'm{i}' for i in range(old-15)]+[f'731.{i}' for i in range(15)]+v.EXTRA
    lookup,pairs,groups,kept = v.registry(names)
    ref,idx = build_field(names)
    assert lookup==ref
    np.testing.assert_array_equal(pairs,idx)
    assert np.asarray(lookup)[kept].tolist()==build_field(names[:old])[0]
    assert len(groups['direct_single'])==108 and len(groups['direct'])==108+3*108*107//2
    assert len(groups['controls'])==102+3*102*101//2
    assert len(groups['own_pairs'])==3*(old+6)
    assert not set(groups['own_pairs'])&set(groups['field'])
    assert all(v.NOMINEE not in lookup[i] and 'm87' not in lookup[i] for i in groups['direct'])


def test_all_contests_chromosomes_and_draws():
    rng = np.random.default_rng(42)
    labels = ['zero','ref','third','external',*v.EXTRA]
    names,spec = build_field(labels)
    n = len(labels)
    groups = contenders(labels,spec,4,labels[:2],[v.NOMINEE])[v.NOMINEE]
    a,b,_ = np.asarray(spec).T
    direct = np.where(~np.isin(a,[2,3,4])&~np.isin(b,[2,3,4]))[0]
    groups.update(direct=direct,direct_single=direct[direct<n])
    counts = rng.integers(3,10,(2,6))
    counts[0,0] = 0
    values = counts[:,:,None]*rng.uniform(.5,1.3,size=(2,6,len(spec)))
    rows = compare(values,counts,names,n,{v.NOMINEE:groups},127,61)[v.NOMINEE]
    report = v.check_rows(values,counts,names,n,groups,rows,127,61)
    assert report['rows']==len(rows) and report['omissions']==6*len(rows)
    assert max(report['errors'].values())<1.e-9
    assert report['criteria']['direct']['lower_97_5']==pytest.approx(rows[-2]['lower_97_5'])
    for key in ('omissions','lower_97_5','gain_pct','winner'):
        altered = copy.deepcopy(rows)
        if key=='omissions':
            altered[-1][key][0] += .005
        elif key=='winner':
            altered[-1][key] = v.NOMINEE
        else:
            altered[-1][key] += .005
        with pytest.raises((AssertionError,ValueError)):
            v.check_rows(values,counts,names,n,groups,altered,127,61)


def test_gene_alignment_and_missing_observations():
    prior = np.array([['A','B','C','D','E'],['1','1','2','X','X']])
    source = {'genes':prior[0],'chromosome':prior[1],
              'modeled':np.array([1,1,0,0,0],bool),
              'pathway_reachable':np.array([0,1,1,0,0],bool),
              'gpr_reachable':np.array([0,0,0,0,1],bool)}
    obs = (np.array(['D','E','A','absent','C']),np.array([10,5]),
           np.array([[8.,9.],[np.nan,1.],[2.,3.],[7.,7.],[5.,6.]]))
    coverage,idx,clock,chrom,answer = v.align(source,[0,5,10],obs,'peers',['X','2'])
    np.testing.assert_array_equal(idx,[4,2,2])
    np.testing.assert_array_equal(clock,[1,2,1])
    np.testing.assert_array_equal(chrom,[0,1,1])
    np.testing.assert_array_equal(answer,[1.,5.,6.])
    assert coverage==dict(assigned=2,measured=2,observations=3,minutes=[10,5])


def test_blocked_search_and_identical_or_degenerate_columns():
    rng = np.random.default_rng(42)
    flat = rng.normal(size=(11,1500))
    flat[:,10:100] = flat[:,[0]]
    w = rng.uniform(size=(113,11))
    groups = {str(i):np.flatnonzero(rng.random(1500)<.5) for i in range(7)}
    groups['copies'] = np.arange(10,100)
    for name,value in v.minima(flat,w,groups).items():
        np.testing.assert_allclose(value,np.min(w@flat[:,groups[name]],axis=1))


def test_measurement_losses_mix_before_absolute_value():
    names = ['zero','731.coupled',*v.EXTRA]
    field,spec = build_field(names)
    answer = np.array([3.,1.,-2.,4.])
    measured = np.array([[0,1],[1,1],[1,0],[1,1]])
    raw = {name:np.array([[1.,-3.],[1.,2.]])*i for i,name in enumerate(names)}
    chrom = np.array([1,0,1,1])
    predicted = np.stack([a[tuple(measured.T)] for a in raw.values()])
    actual = np.column_stack([np.bincount(chrom,abs(r*predicted[i]+(1-r)*predicted[j]-answer))
                              for i,j,r in spec])
    index = np.array([1,1,0,1])
    clock = np.array([0,1,1,1])
    error,n = v.remeasure(names,np.asarray(spec),raw,index,clock,chrom,answer,actual)
    assert error<1.e-12 and n==len(field)
    actual[0,-1] += .2
    with pytest.raises(AssertionError):
        v.remeasure(names,np.asarray(spec),raw,index,clock,chrom,answer,actual)


def test_shared_measurement_clock_and_attribution():
    a = (np.array(['a','b','c']),np.array([1440,60]),np.array([[2.,3.],[1.,2.],[3.,5.]]))
    b = (np.array(['c','b','a']),np.array([10,1440]),np.array([[7.,9.],[8.,np.nan],[5.,7.]]))
    x,y = v.common(a,b)
    np.testing.assert_array_equal(x[0],['a','c'])
    np.testing.assert_array_equal(y[0],x[0])
    np.testing.assert_array_equal(x[-1],[[2.],[3.]])
    np.testing.assert_array_equal(y[-1],[[7.],[9.]])
    records = {k:{label:dict(lower_97_5=.1,omissions=[.1,.2])
                  for label in ('direct','731.coupled',*v.EXTRA[1:])} for k in v.PRIMARY}
    assert v.decision(records)==(True,True)
    records[v.PRIMARY[2]]['1022.instant']['lower_97_5'] = 0.
    assert v.decision(records)==(True,False)
    records[v.PRIMARY[0]]['direct']['omissions'][1] = -.01
    assert v.decision(records)==(False,False)


def test_same_coordinate_count_and_forcing_exclusion():
    axis = np.zeros((2,3))
    axis[1,:2] = .5
    fields = dict(activity=axis,rna=axis,travel=np.zeros((2,3,4)),protein=axis,site_abundance=axis)
    report = v.by_group(fields,np.array([0]),.1)
    assert report==dict(by_group=dict(activity=1,rna=2,travel=0),coordinates=17,genes={'rna':2},changed=3)
