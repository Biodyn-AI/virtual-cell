"""Synthetic-only tests for the two-site HaCaT assessment."""
from itertools import combinations

import numpy as np
import pytest

from scripts import systems_hacat_test as sc
from scripts import systems_profile_shape_test as old
from vhcell.systems_field import build_field
from vhcell.systems_source_field import compare, draws_for


def test_full_field_and_refit_budget():
    individuals = [f'direct{i}' for i in range(102)]+old.local.NEW+old.distal.NEW+old.basis.NEW+old.NEW
    names,spec,g = sc.field(individuals,old.NOMINEE)
    assert len(names)==len(set(names))==len(spec)==51245
    expected = dict(field=50692,unrestricted=51244,single=184,own_pairs=552,
                    historical=46376,through750=35960,new=4316,current=10045,profiles=1247,
                    shapes=92,controls=852,matched=51,prior_controls=715,prior_matched=22,
                    refits_all=10291,refits_single=82,direct=15555,hybrid=25092)
    assert {k:len(v) for k,v in g.items()}==expected
    assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
    assert set(g['field'])==set(g['direct'])|set(g['hybrid'])|set(g['current'])
    assert set(g['current'])<set(g['refits_all'])<set(g['unrestricted'])
    assert all(min(spec[i][:2])>=102 for i in g['refits_all'])
    pair = sc.pair_groups(names,spec,g)
    assert {k:len(v) for k,v in pair.items()}==dict(unrestricted=51244,refits_all=10291,
                                                   single=185,controls=852,matched=51)
    assert all(names.index(sc.PAIR) not in v for v in pair.values())
    assert all(names.index(k) in pair['single'] for k in ('784.shape_no_hinges','784.shape_net',old.NOMINEE))
    with pytest.raises(ValueError):
        sc.field(individuals[:-1],old.NOMINEE)


def tiny():
    y = np.array([0.,-1.,2.,np.nan,3.,0.,1.])
    predictions = np.array([[0.,0.,1.,777.,3.,1.,2.],
                            [-2.,-2.,1.,888.,2.,0.,0.],
                            [2.,0.,3.,999.,4.,0.,2.]])
    chrom = np.array(['1','1','X','M','2','X','2'])
    return y,predictions,chrom


def test_naive_mixing_zero_missing_and_whole_chromosome_deletion():
    y,pred,chrom = tiny()
    labels,spec = build_field(['nominee','left','right'])
    v,n,roster = sc.totals(y,pred,chrom,spec)
    assert roster==['1','2','X']
    np.testing.assert_array_equal(n,[[2,2,2]])
    for j,(a,b,w) in enumerate(spec):
        for i,key in enumerate(roster):
            use = chrom==key
            expected = sum(abs(w*pred[a,use]+(1-w)*pred[b,use]-y[use]))
            assert v[0,i,j]==expected
    # Opposite residuals can cancel. Averaging the two absolute errors is wrong.
    assert not v[:,:,labels.index('50%:left+right')].any()


def test_reselection_against_brute_force_and_prior_engine():
    labels = ['new','one','two','three']
    v = np.array([[[3.,1.,9.,5.],[3.,4.,1.,6.],[3.,5.,1.,5.]]])
    n = np.ones((1,3))
    groups = {'unrestricted':np.array([1,2,3]),'field':np.array([1,3])}
    draws = 400
    rows = sc.contests(v,n,labels,labels,groups,'new',draws)
    trusted = compare(v,n,labels,4,{'new':groups},draws,637)['new']
    for row in rows:
        prior = next(r for r in trusted if r['comparison']==row['comparison'])
        for key in ('winner','gain','lower_95','upper_pct_97_5','lower_98_75','omissions'):
            assert row[key]==prior[key]
    primary = next(r for r in rows if r['comparison']=='unrestricted')
    assert primary['omission_winners']==['two','one','one']
    np.testing.assert_allclose(primary['omissions'],[-2.,0.,-.5])
    sample = draws_for(3,draws,637)[-draws:]
    exact = np.array([min(weights@v[0,:,j] for j in (1,2,3))/3.-3. for weights in sample])
    assert primary['lower_97_5']==pytest.approx(np.quantile(exact,.0125))


def test_secondary_pair_is_fixed_and_does_not_change_primary_point_or_schedule():
    labels = ['new','one','two','ordinary pair',sc.PAIR]
    singles = labels[:3]
    v = np.array([[[3.,1.,9.,5.,.5],[3.,4.,1.,6.,.5],[3.,5.,1.,5.,.5]]])
    n = np.ones((1,3))
    main = {'unrestricted':np.array([1,2,3,4])}
    second = {'unrestricted':np.array([0,1,2,3])}
    rows = sc.contests(v,n,labels,singles,main,'new',400,second)
    a,b = [next(r for r in rows if r['model']==k and r['comparison']=='unrestricted')
           for k in ('new',sc.PAIR)]
    assert a['winner']==sc.PAIR and a['gain']==-2.5
    assert b['winner']=='new' and b['gain']==2.5
    assert b['search_sensitivity']['nonpositive']==0
    assert sc.repeat(rows,'new')
    assert {r['comparison'] for r in rows if r['model']==sc.PAIR}>=set(singles)


def test_resolution_and_reference_disjointness():
    tails = sc.search_tail(np.linspace(-1.,1.,65536))
    assert tails['nonpositive']==32768
    assert tails['lower']['185']==pytest.approx(-1.+2.*.0125/185.)
    assert tails['lower']['51245'] is None
    assert tails['lower']['1000'] is None
    y,pred,chrom = tiny()
    ref = y.copy()
    ref[0] = 4.
    v,n,roster = sc.totals(y,pred,chrom,[(0,0,1.)])
    row = sc.reference(y,ref,chrom,roster,v,n,0,'new',512)
    assert row['comparison']=='single_replicate'
    assert row['rival_loss']==pytest.approx(4/6)
    assert row['loss']==pytest.approx(v.sum()/6)
    assert row['omissions'][0]<0


def test_both_labs_all_schedules_and_strict_omissions():
    record = dict(model='new',comparison='field',gain=.01,omissions=[.01,.003],
                  lower_97_5=.002,lower_98_75=-.002)
    assert sc.repeat([record],'new')
    assert not sc.repeat([dict(record,gain=0.)],'new')
    assert not sc.repeat([dict(record,model='secondary')],'new')
    runs = {'16384':[record],'65536':[record]}
    assert sc.passes(runs,'97_5')=={'new/field':True}
    assert sc.passes(runs,'98_75')=={'new/field':False}
    runs['65536'] = [dict(record,omissions=[0.,.1])]
    assert sc.passes(runs,'97_5')=={'new/field':False}
    assert not sc.joint({'Nanyang':{'a':True},'Emory':{'a':False}})['a']
    with pytest.raises(ValueError):
        sc.joint({'Nanyang':{'a':True}})


def test_missingness_and_coverage():
    y,_,chrom = tiny()
    packet = dict(y=y,single=np.stack([y]*3),omit=np.stack([y]*3),chromosome=chrom)
    sc.validate_targets(packet,6,3)
    with pytest.raises(ValueError):
        sc.validate_targets(packet,7,3)
    with pytest.raises(ValueError):
        sc.validate_targets(packet,6,4)
    for invalid in [np.nan,np.inf]:
        packet['single'][2,5]=invalid
        with pytest.raises(ValueError):
            sc.validate_targets(packet,6,3)


def test_nested_dependency_integrity():
    pins = {}
    pairs = [''.join(p) for p in combinations('0123',2)]
    sc.parents('join',{k:k for k in '0123'},pins)
    for k in '0123':
        sc.parents(k,{p:p for p in pairs if k in p},pins)
    with pytest.raises(ValueError):
        sc.parents('0',{'01':'other','02':'02','03':'03'},pins)
    with pytest.raises(ValueError):
        sc.parents('01',{'0':'0'},pins)


def test_pinned_split_and_real_use_guard():
    signature = dict(study=786,plan='one',source='two',design='three',code={'a':'b'},
                     synthetic=False,locks={'787':'fit','788':'score'})
    sc.require_note(signature,signature)
    for changed in [dict(synthetic=True),dict(locks={'787':'fit'}),dict(source='changed')]:
        with pytest.raises(ValueError):
            sc.require_note(signature|changed,signature)


def test_prediction_join_and_partition_guards():
    meta = dict(genes=np.array(list('abcdef')),chromosome=np.array(list('123412')),
                fold=np.array([1,2,3,0,1,2]))
    bank = np.arange(30.).reshape(5,6)
    names = ['a','b','c']
    outer = dict(**meta,names=names,ids=np.array([0,4]),log2_change=bank[2:,[0,4]])
    sc.check_fold(outer,meta,bank,'1',names,2)
    pair = dict(**meta,names=names,ids=np.array([0,1,4,5]),log2_change=np.zeros((3,4,17)))
    sc.check_fold(pair,meta,bank,'12',names,2)
    for changed in [dict(ids=np.array([1,4])),dict(names=names[::-1]),
                    dict(log2_change=outer['log2_change']+1),dict(genes=meta['genes'][::-1])]:
        with pytest.raises((ValueError,AssertionError)):
            sc.check_fold(outer|changed,meta,bank,'1',names,2)
    pair['log2_change'][1,0,2]=np.nan
    with pytest.raises(ValueError):
        sc.check_fold(pair,meta,bank,'12',names,2)


def test_small_complete_panels(tmp_path,monkeypatch):
    y,pred,chrom = tiny()
    members = [sc.NOMINEE,'784.shape_no_hinges',old.NET]
    labels,spec = build_field(members)
    main = {'unrestricted':np.arange(1,len(labels))}
    other = {'unrestricted':np.flatnonzero(np.array(labels)!=sc.PAIR)}
    monkeypatch.setattr(sc,'SIZES',(128,512))
    point,metrics = sc.panel(tmp_path,'synthetic',y,pred,chrom,members,labels,spec,main,other,y)
    assert point['observations']==6 and len(metrics)==4
    assert set(point['runs'])<={'128','512'}
    records = point['runs']['128']
    assert len([r for r in records if r['comparison']=='single_replicate'])==2
    assert len([r for r in records if r['model']==old.NET])==len(members)-1
    with np.load(tmp_path/'synthetic.npz') as loss:
        assert loss['values'].shape==(1,3,len(labels))


def test_secondary_does_not_override_primary_or_stricter_gate():
    def outcomes(primary,secondary):
        return {sc.NOMINEE+'/unrestricted':primary,sc.PAIR+'/unrestricted':secondary}
    panels = {site+suffix:dict(decisions={'97_5':outcomes(True,True),
                                          '98_75':outcomes(False,True)})
              for site in sc.SITES for suffix in ('','_omit1','_omit2','_omit3')}
    panels['Emory']['decisions']['97_5']=outcomes(False,True)
    verdict = sc.decisions(panels)
    assert not verdict['primary'] and verdict['secondary'] and not verdict['simultaneous']
    assert verdict['97_5']['all_omitted'][sc.NOMINEE+'/unrestricted']
