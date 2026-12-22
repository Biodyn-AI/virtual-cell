"""All studies 838/840 are represented by synthetic test doubles here."""
import hashlib
import json

import numpy as np
import pytest

from scripts import systems_polysome_evaluation as audit


def label_bank(extra=1):
    return [*audit.prior.LABELS,audit.NOMINEE,*[f'x{i}' for i in range(extra-1)]]


@pytest.mark.parametrize('n',[1,12])
def test_registration_fields_and_order(n):
    labels=label_bank(n)
    names,columns,groups=audit.roster(labels,audit.NOMINEE)
    assert names==audit.prior.studies.roster(labels)+['reference']
    assert len(set(names))==len(names)==len(columns)+1
    count=lambda k:k+3*k*(k-1)//2
    assert len(groups['all'])==count(34+n)-1
    assert len(groups['matched'])==count(25+n)-1
    assert len(groups['separate'])==count(33+n)
    assert len(groups['prior837'])==count(34)
    assert len(groups['singles'])==33+n
    assert groups['reference'].tolist()==[len(names)-1]
    assert set(groups)=={'all','matched','singles','separate','prior837','reference',*labels}-{audit.NOMINEE}
    for key in ('all','matched','singles','separate','prior837'):
        assert 34 not in groups[key] and len(names)-1 not in groups[key]
    assert names.index('25%:local_curve+fraction_calibration') in groups['matched']
    assert names.index('25%:zero+fraction_calibration') not in groups['separate']


def test_reject_bad_names():
    good=label_bank()
    for changed in [good[::-1],label_bank(13),good+['reference'],good+['all'],good+['a+b'],good+['1:y'],good*2]:
        with pytest.raises(ValueError):
            audit.roster(changed,audit.NOMINEE)
    with pytest.raises(ValueError):
        audit.roster(good,'invented')


def synthetic(n=48,r=3):
    rng=np.random.default_rng(98+r)
    labels=label_bank()
    x=rng.normal(size=(n,r,len(labels)))
    y=rng.normal(size=(n,r))
    ref=rng.normal(size=y.shape)
    chrom=np.array(['1','10','3','M','X'])[rng.integers(0,5,n)]
    return labels,x,y,ref,chrom


def test_arithmetic_against_naive_reselection():
    labels,x,y,ref,chrom=synthetic(r=5)
    x[:,:,34]=y+.1
    names,_,fields=audit.roster(labels,audit.NOMINEE)
    records=audit.assess(labels,x,y,ref,chrom,sizes=(64,128))
    assert list(records['runs'])==['64','128']
    old_names,p,_=audit.prior.old.mixtures(labels,x)
    assert old_names==names[:-1]
    errors=np.abs(np.concatenate([p,ref[:,:,None]],axis=-1)-y[:,:,None])
    order,n=np.unique(chrom,return_counts=True)
    by_rotation=np.stack([errors[chrom==c].sum(0) for c in order],axis=1)
    np.testing.assert_allclose(records['rotation_sums'],by_rotation)
    np.testing.assert_allclose(records['absolute_error_sums'],by_rotation.mean(0))
    point=errors.mean((0,1))
    np.testing.assert_allclose(list(records['mae'].values()),point)
    omit=np.stack([errors[chrom!=c].mean((0,1)) for c in order])
    for size,report in records['runs'].items():
        w=np.random.default_rng(841).multinomial(len(n),np.full(len(n),1/len(n)),size=int(size))
        boot=w@by_rotation.mean(0)/(w@n)[:,None]
        assert set(report)==set(fields)
        for key,ids in fields.items():
            row=report[key]
            best=point[ids].min()
            assert row['best']==names[ids[point[ids].argmin()]]
            assert row['gain']==pytest.approx(100*(1-point[34]/best))
            ratio=100*(1-boot[:,34]/boot[:,ids].min(1))
            delta=boot[:,ids].min(1)-boot[:,34]
            tails=[.00625,.99375]
            np.testing.assert_allclose([row['lower'],row['upper']],np.quantile(ratio,tails))
            np.testing.assert_allclose([row['absolute_lower'],row['absolute_upper']],np.quantile(delta,tails))
            np.testing.assert_allclose(list(row['omissions'].values()),100*(1-omit[:,34]/omit[:,ids].min(1)))
            assert list(row['omission_winners'].values())==[names[i] for i in ids[omit[:,ids].argmin(1)]]


def test_perfect_rival_and_ties_fail_closed():
    labels,x,y,ref,chrom=synthetic()
    x[:,:,0]=y
    x[:,:,1]=y
    records=audit.assess(labels,x,y,ref,chrom,sizes=(32,64))
    assert list(records['runs'])==['32']
    row=records['comparisons']['all']
    assert row['gain'] is None and row['lower'] is None and not row['pass_site']
    assert row['best']=='zero' and row['absolute_gain']<0
    json.dumps(records,allow_nan=False)


def test_separate_gain_triggers_second_run_even_with_sharing_winner():
    labels,x,y,ref,chrom=synthetic(r=2)
    x[:,:,:]=y[:,:,None]+.75
    x[:,:,34]=y-.25
    records=audit.assess(labels,x,y,ref,chrom,sizes=(32,64))
    assert len(records['runs'])==2
    assert records['comparisons']['separate']['gain']>0
    assert not records['comparisons']['all']['pass_site']


@pytest.mark.parametrize('r',[2,3,5])
def test_targets_exclude_matching_index(r):
    rng=np.random.default_rng(92)
    raw=rng.integers(0,100,(64,2,2,r)).astype(float)
    fold=np.arange(len(raw))%4
    for q in (.1,1.):
        y,ref=audit.outcomes(raw,fold,q)
        scale=np.nanmedian(np.where(raw[fold!=1]>0,raw[fold!=1],np.nan),axis=0)
        levels=np.log2(1+raw[1]/(q*scale))
        d=levels[1,1]-levels[0,1]
        np.testing.assert_allclose(ref[1],d)
        np.testing.assert_allclose(y[1],[np.delete(d,k).mean() for k in range(r)])
        changed=raw.copy()
        changed[1,1,1,0]+=500
        again,other=audit.outcomes(changed,fold,q)
        assert again[1,0]==y[1,0] and other[1,0]!=ref[1,0]


def test_pairs_do_not_replace_missing_labs():
    def panels(group):
        return {f'{site}_polysome_{q}':{'comparisons':{k:{'pass_site':True} for k in audit.LEAD}}
                for site in audit.SITES[group] for q in (.1,1.)}
    records=panels('candidate')
    records['CuritibaO_polysome_0.1']['comparisons']['matched']['pass_site']=False
    assert audit.decisions('candidate',records)=={'primary':True,'sensitivity':True}
    records['Curitiba_polysome_0.1']['comparisons']['matched']['pass_site']=False
    assert audit.decisions('candidate',records)=={'primary':False,'sensitivity':True}
    del records['Curitiba_polysome_0.1']
    with pytest.raises(ValueError):
        audit.decisions('candidate',records)
    assert audit.decisions('curie',panels('curie'))=={'primary':None,'sensitivity':None}


def registration(home,mocks,damage=None):
    """Simulate both complete signed receipts using random counts and dummy metadata."""
    from types import SimpleNamespace
    r=audit.release
    site='Curie'
    group='curie'
    locked=dict(study=838,assessment={audit.PROGRAM:r.sha(audit.REPO/audit.PROGRAM)},
                forecast={audit.FORECAST:'b'*64},plans={audit.PLAN:audit.PLAN_PIN})
    if damage=='lock':
        locked['assessment']={}
    lock=home/'lock.json'
    pin=r.save(lock,locked)
    mocks.setattr(r,'verify',lambda group,path,pin:r.receipt(path,pin))
    spec=dict(url='dummy',modified='never',size=1,header_sha256='e'*64,series='G',project='P')
    mocks.setattr(r.secondary,'specification',lambda:{site:spec})
    axis=np.arange(10000,dtype=np.int64)
    chromosome=(axis%20+1).astype(str)
    ref=SimpleNamespace(genes=axis,chromosome=chromosome)
    mocks.setattr(r.roster,'reference',lambda:ref)
    axis_pin=hashlib.sha256(axis.astype('<i8').tobytes()).hexdigest()
    store=home/'release'/group
    forecasts=home/'forecasts'/group
    for folder in (store/'private',store/'visible',forecasts):
        folder.mkdir(parents=True)
    identity=dict(study=838,lock=pin,synthetic=False,group=group)
    source=dict(**identity,source=site,origin=spec.copy(),etag=None,sha256='d'*64)
    if damage=='origin':
        source['origin']['project']='x'
    source['receipt']=hashlib.sha256(r.encode(source)).hexdigest()
    raw=np.random.default_rng(848).integers(0,120,size=(len(axis),2,2,3)).astype(np.float64)
    visible=r.visible(raw)
    if damage=='alignment':
        raw[0,1,0,2]+=1
    name=site+'.npz'
    private=r.publish_packet(store/'private',name,dict(common=axis,raw=raw))
    view=r.publish_packet(store/'visible',name,dict(axis=axis,visible=visible))
    release=dict(**identity,sources={site:source},private={name:private},visible={name:view})
    if damage=='private_hash':
        release['private'][name]='a'*64
    if damage=='visible_hash':
        release['visible'][name]='b'*64
    if damage=='release':
        release['synthetic']=True
    acquired=r.save(store/'issued.json',release)
    labels=label_bank()
    files={}
    groups=audit.prior.old.split.split_axis(chromosome)
    for q in (.1,1.):
        x=np.full((len(axis),3,len(labels)),45.)
        change=np.column_stack([audit.prior.old.assay(v,groups,q)[:,3] for v in visible])
        x[:,:,0]=0
        x[:,:,1]=change
        x[:,:,2]=change*.5
        if q==1 and damage=='change':
            x[-1,-1,1]+=.01
        if q==1 and damage=='bad':
            x[-1,-1,-1]=np.nan
        file=forecasts/f'{site}_polysome_{q}.npy'
        np.save(file,x,allow_pickle=False)
        files[file.name]=r.sha(file)
    note=dict(study=840,lock=pin,synthetic=False,acquisition=acquired,nominee=audit.NOMINEE,
              labels=labels,group=group,files=files,axis={site:axis_pin})
    if damage=='forecast':
        note['synthetic']=True
    if damage=='study':
        del note['study']
    if damage=='last':
        files[file.name]='0'*64
    if damage=='extra':
        files['Curie_polysome_1.npy']='0'*64
    if damage=='axis':
        note['axis'][site]='1'*64
    if damage=='acquisition':
        note['acquisition']='3'*64
    joined=r.save(forecasts/'issued.json',note)
    return group,store.parent,forecasts.parent,home/'out',lock,pin,joined,audit.NOMINEE


@pytest.mark.parametrize('bad',['lock','origin','release','forecast','study','axis','last','extra',
                               'acquisition','change','visible_hash','bad'])
def test_block_opening_private_before_preflight(tmp_path,monkeypatch,bad):
    args=registration(tmp_path.resolve(),monkeypatch,bad)
    original=audit.release.safe
    def guard(directory,key):
        if directory==args[1]/args[0]/'private':
            pytest.fail('Opened private packet before checking all estimates')
        return original(directory,key)
    monkeypatch.setattr(audit.release,'safe',guard)
    with pytest.raises(ValueError):
        audit.evaluate(*args)
    assert not args[3].exists()


@pytest.mark.parametrize('bad',['private_hash','alignment'])
def test_block_scoring_before_full_packet_checks(tmp_path,monkeypatch,bad):
    args=registration(tmp_path.resolve(),monkeypatch,bad)
    monkeypatch.setattr(audit,'assess',lambda *args:pytest.fail('Scored an invalid packet'))
    with pytest.raises(ValueError):
        audit.evaluate(*args)
    assert not args[3].exists()


def test_simulate_issue(tmp_path,monkeypatch):
    args=registration(tmp_path.resolve(),monkeypatch)
    pin=audit.evaluate(*args)
    path=args[3]/'curie'/'scores.json'
    note=audit.release.receipt(path,pin)
    assert note['forecasts']==args[-2] and note['lock']==args[-3]
    assert note['decisions']==dict(primary=None,sensitivity=None)
    assert note['names'][-1]=='reference'
    assert note['fields']['zero']==[0]
    assert set(note['panels'])==set(audit.panels('curie'))
    for panel in note['panels'].values():
        assert panel['genes']==10000 and panel['rotations']==3
        assert list(panel['runs'])==['16384']
        assert not panel['comparisons']['all']['pass_site']
    with pytest.raises(ValueError):
        audit.evaluate(*args)
    assert audit.release.sha(path)==pin
