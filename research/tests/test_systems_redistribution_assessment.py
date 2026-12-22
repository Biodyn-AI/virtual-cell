"""Study 798 uses fabricated counts and forecasts only in these tests."""
import json

import numpy as np
import pytest

from scripts import systems_redistribution_assessment as study
from vhcell.systems_field import build_field


def test_roster():
    labels, spec, groups = study.field()
    assert len(labels) == len(spec) == len(set(labels)) == 51245
    for name in (study.NOMINEE, study.PAIR):
        index = labels.index(name)
        assert all(index not in ids for ids in groups[name].values())
        assert len(groups[name]['unrestricted']) == 51244
        assert len(groups[name]['refits_all']) == 7314
        assert len(groups[name]['controls']) == 12
    main = groups[study.NOMINEE]
    assert len(main['historical']) == 44807
    assert len(main['previous_refits']) == 5017
    assert len(main['refits']) == 7107
    assert len(main['profiles']) == 176
    assert len(main['field']) == 50692
    assert len(main['own_pairs']) == 552
    assert len(main['conventional']) == 925
    assert len(groups[study.PAIR]['field']) == 50142
    assert groups[study.PAIR]['unrestricted'].size == 51244
    assert labels.index(study.PAIR) in main['field']
    assert labels.index(study.NOMINEE) in groups[study.PAIR]['field']


@pytest.mark.parametrize('q',[.1,1.])
def test_complements_and_training_scales(q):
    raw = np.random.default_rng(798).integers(1,80,(32,2,2,3))
    raw[0] = 0
    folds = np.repeat(np.arange(4),8)
    y,ref = study.targets(raw,folds,q)
    z = np.log2(1 + raw[:8]/(q*np.median(raw[8:],axis=0)))
    frac = z[:,:,1]-z[:,:,0]
    single = frac[:,1]-frac[:,0]
    np.testing.assert_allclose(ref[:8],single,atol=1.e-14)
    for k in range(3):
        np.testing.assert_allclose(y[:8,k],np.delete(single,k,axis=1).mean(1),atol=1.e-14)
        altered = raw.copy()
        altered[:8,:,:,k] += 500
        np.testing.assert_array_equal(y[:8,k],study.targets(altered,folds,q)[0][:8,k])
    for bad in (raw[...,:2],raw-1,np.zeros_like(raw)):
        with pytest.raises(ValueError):
            study.targets(bad,folds,q)


def test_pooled_rotation_arithmetic():
    labels = ['a','b','c']
    _,spec = build_field(labels)
    rng = np.random.default_rng(797)
    y = rng.normal(size=(11,3))
    p = rng.normal(size=(3,11,3))
    ref = rng.normal(size=(11,3))
    chrom = np.array(list('11122222334'))
    v,n,r,order = study.totals(y,ref,p,chrom,spec)
    assert order == list('1234') and n.tolist() == [3,5,2,1]
    expected = np.stack([abs(i*p[a]+(1-i)*p[b]-y) for a,b,i in spec])
    for j,c in enumerate(order):
        np.testing.assert_allclose(v[:,j,:],expected[:,chrom==c].sum(1).T)
        np.testing.assert_allclose(r[:,j],abs(y-ref)[chrom==c].sum(0))
    np.testing.assert_allclose(v.mean(0).sum(0)/len(y),expected.mean((1,2)))


def test_uncertainty_chromosome_reselection_and_pair_order():
    individuals = [study.NOMINEE,'regional_core','regional_mixed',study.NET,'688.zero']
    labels,spec = build_field(individuals)
    n = np.array([3,5,2,4])
    v = np.random.default_rng(798).random((4,len(spec)))+.1
    v[:,0] = .05
    reference = np.array([1.,2.,3.,1.])
    groups = {name:{'unrestricted':np.flatnonzero(np.array(labels)!=name)}
              for name in (study.NOMINEE,study.PAIR)}
    rows = study.intervals(v,n,reference,labels,individuals,groups,256)
    assert study.repeat(rows)
    draws = np.random.default_rng(689).integers(4,size=(256,4))
    avg = v[draws].sum(1)/n[draws].sum(1)[:,None]
    omit = np.stack([np.delete(v,i,axis=0).sum(0)/np.delete(n,i).sum() for i in range(4)])
    for name in groups:
        j = labels.index(name)
        row = rows[name]['unrestricted']
        margins = np.delete(avg,j,axis=1).min(1) - avg[:,j]
        np.testing.assert_allclose(row['lower_98_75'],np.quantile(margins,.00625))
        np.testing.assert_allclose(row['omissions'],np.delete(omit,j,axis=1).min(1)-omit[:,j])
        np.testing.assert_allclose(rows[name]['reference']['gain'],(reference-v[:,j]).sum()/n.sum())
    assert rows[study.NOMINEE]['unrestricted']['search']['lower']['51245'] is None
    assert rows[study.NET][study.NOMINEE]['model'] == study.NET
    assert '688.zero' in rows['reference']
    with pytest.raises(ValueError):
        study.judge({'16384':rows},'97_5')


def test_receipt_rejects_transposition_and_tamper(tmp_path):
    file = tmp_path/'Colorado.npz'
    file.write_bytes(b'synthetic')
    note = dict(study=796,synthetic=False,files={file.name:study.sha(file)})
    receipt = tmp_path/'issued.json'
    receipt.write_text(json.dumps(note))
    pin = study.sha(receipt)
    assert study.release(tmp_path,pin,{'study':796},[file.name]) == note
    with pytest.raises(ValueError):
        study.release(tmp_path,pin,{'study':797},[file.name])
    file.write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.release(tmp_path,pin,{'study':796},[file.name])


def make_packet():
    chrom = np.array([str(i) for i in np.arange(32)%8])
    axis = np.arange(len(chrom))
    labels = study.METHODS
    values = np.zeros((len(labels),len(axis),3))
    values[labels.index('regional_core')] = 4
    values[labels.index('profile_average')] = 1
    return dict(common=axis,chromosome=chrom,groups=study.profile.split.split_axis(chrom),
                labels=np.asarray(labels),predictions=values)


@pytest.mark.parametrize('bad',['order','labels','zero','axis','missing','average','external'])
def test_forecast_packet(bad):
    packet = make_packet()
    check = (packet['chromosome'].copy(),len(packet['common']),8)
    study.validate_bank(packet,*check)
    if bad == 'order':
        packet['common'][2] = 4
    elif bad == 'labels':
        packet['labels'] = packet['labels'][::-1]
    elif bad == 'zero':
        packet['predictions'][study.METHODS.index('688.zero')] = 1.
    elif bad == 'axis':
        packet['chromosome'][3] = '1'
    elif bad == 'missing':
        packet['predictions'][-2,2,1] = np.nan
    elif bad == 'external':
        packet['predictions'][1,:,1] = 1.
    else:
        packet['predictions'][-1,0,1] = .5
    with pytest.raises((AssertionError,ValueError)):
        study.validate_bank(packet,*check)


def test_separate_sites_scales_and_omissions():
    keys = [f'{m}/{g}' for m in (study.NOMINEE,study.PAIR) for g in study.LEAD]
    panels = {key:{endpoint:{'decisions':{level:dict.fromkeys(keys,True) for level in ('97_5','98_75')}}
                   for endpoint in ('all','omit1','omit2','omit3')} for key in study.PANELS}
    panels['Colorado_primary']['omit1']['decisions']['97_5'][keys[0]] = False
    panels['Karolinska_sensitivity']['all']['decisions']['97_5'][keys[0]] = False
    panels['Karolinska_primary']['all']['decisions']['98_75'][keys[2]] = False
    decisions = study.decisions(panels)
    assert decisions['primary']['success'] and not decisions['sensitivity']['success']
    assert not decisions['primary']['secondary'] and not decisions['primary']['simultaneous']
    assert not decisions['primary']['all_omitted']['97_5'][keys[0]]


def test_four_packet_join_and_chain(tmp_path,monkeypatch):
    """Test local release formats with synthetic axes and artificially small size gates."""
    from types import SimpleNamespace
    from scripts import systems_redistribution_acquisition as acquire
    from scripts import systems_redistribution_forecast as issue
    from scripts.systems_serum_test import write, inventory

    packet = make_packet()
    axis = packet['common']
    base = tmp_path/'2026-12-18-systems-redistribution-acquisition'
    dest = tmp_path/'2026-12-18-systems-redistribution-assessment'
    root = tmp_path/'2026-12-18-systems-redistribution-forecast/predictions'
    locks = {'796':'a','797':'b','798':'c'}
    raw = np.ones((len(axis),2,2,3))
    monkeypatch.setattr(acquire,'ROOT',base)
    monkeypatch.setattr(study,'frozen',lambda d:locks)
    monkeypatch.setattr(study.atlas,'reference',lambda:SimpleNamespace(chromosome=packet['chromosome']))
    validate = study.validate_bank
    monkeypatch.setattr(study,'validate_bank',lambda bank,chrom:validate(bank,chrom,len(axis),8))
    monkeypatch.setattr(issue,'check',lambda idx,x:np.testing.assert_equal(raw,x))
    source = base/'issued'
    source.mkdir(parents=True)
    for site in study.SITES:
        np.savez(source/(site+'.npz'),common=axis,raw=raw)
    pin = write(source/'issued.json',dict(study=796,plan=acquire.PLAN,code=acquire.stamp(),
                synthetic=False,lock='a',locks={'797':'b','798':'c'},files=inventory(source)))
    signature = dict(study=797,plan=issue.PLAN,code=issue.stamp(),acquisition=pin,
                     nominee=issue.NOMINEE,pair=issue.PAIR,methods=issue.METHODS,
                     synthetic=False,baseline=issue.EARLIER,overlay=issue.SPLIT_PIN)
    panels,files = {},{}
    for key,(_,q) in study.PANELS.items():
        folder = root/key
        prior = folder/'prior'
        prior.mkdir(parents=True)
        np.savez(prior/'forecasts.npz',**dict(packet,labels=packet['labels'][:173],
                                             predictions=packet['predictions'][:173]))
        old = write(prior/'issued.json',dict(study=792,methods=issue.METHODS[:173],
                    q=q,lock=issue.EARLIER,files=inventory(prior)))
        np.savez(folder/'forecasts.npz',**packet)
        files[key+'/forecasts.npz'] = study.sha(folder/'forecasts.npz')
        panels[key] = write(folder/'issued.json',dict(signature,panel=key,prior=old,files=inventory(folder)))
    join = write(root/'issued.json',dict(signature,files=files,panels=panels))
    banks = study.load(dest,pin,join)[2]
    assert set(banks)==set(study.SITES)
    (root/'Karolinska_sensitivity/prior/forecasts.npz').write_bytes(b'tamper')
    with pytest.raises(ValueError):
        study.load(dest,pin,join)
