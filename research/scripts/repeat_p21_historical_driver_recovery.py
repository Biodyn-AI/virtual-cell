"""Recompute historical p21 contrasts and preserve the original source and forecast banks."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.integrate import solve_ivp

from repeat_p21_probability109_issue import SOURCE,checked
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def calibrated_scores(center,target,lab,fold):
    """Independently recover the signed nine-quantile scores for one point forecast."""
    levels=np.arange(1,10)/10
    loss=np.full(len(target),np.nan)
    for held in sorted(set(fold)):
        train=(fold!=held)&np.isfinite(target);keep=fold==held
        offsets=target[train]-center[train]
        weight=np.array([.5/np.count_nonzero(lab[train]==j) for j in (0,1)])[lab[train]]
        order=np.argsort(offsets,kind='stable')
        position=(np.cumsum(weight[order])-weight[order]/2)
        shift=np.interp(levels,position,offsets[order])
        error=target[keep,None]-center[keep,None]-shift[None,:]
        loss[keep]=(.5*abs(error)+(levels-.5)*error).mean(1)
    return loss


def period_means():
    """Integrate both published ODEs and cumulative protein using adaptive IVP steps."""
    period=5.5;width=.37*period
    basal=1.;pulse=1+6.898*60**1.8/(12.3**1.8+60**1.8)
    state=np.array([1.,1.,0.]);means=[]
    for _ in range(3):
        start=state[-1]
        for duration,input_level in [(width,pulse),(period-width,basal)]:
            answer=solve_ivp(lambda _,v:[.27*(input_level-v[0]),.7916*(v[0]-v[1]),v[1]],
                       [0,duration],state,method='DOP853',rtol=1e-12,atol=1e-12)
            if not answer.success:raise RuntimeError(answer.message)
            state=answer.y[:,-1]
        means.append((state[-1]-start)/period)
    return means


def recover(studies,backup,repo):
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve

    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53'
    stage=root/'p21_historical_driver_diagnosis';published=stage/'published'
    conv=root/'p21_probability109';native=root/'p21_paired_5gy';old=root/'p21_probabilistic_development'
    reads=lambda p:json.loads(p.read_text())
    first=reads(stage/'source_diagnosis.json');second=reads(published/'historical_results.json')
    old_release=reads(old/'recovery.json')
    if reads(stage/'historical_missingness.json')['source']!=old_release['release']:
        raise ValueError('Historical probability field differs')
    verify_signed_receipt(Path(old_release['snapshot']),signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    physical=reads(conv/'conventional.json')
    files=[old/'recovery.json',old/'results.json',native/'issue_manifest.json',native/'held_results.json',conv/'conventional.json']
    with np.load(checked(conv/'conventional/training.npz',physical['training'])) as b:
        keep=b['site']<2;lab=b['site'][keep];fold=b['fold'][keep];target=b['y'][keep];ids=b['ids'][keep]
    files.append(conv/'conventional/training.npz')
    predictions={};reports={};maximum=0.
    for j,g in enumerate(SOURCE):
        src=checked(native/(g+'_early.npz'),first['groups'][g]['source'])
        observed=checked(native/(g+'_outcomes.npz'),physical['receipt_sources'][str(native/(g+'_outcomes.npz'))])
        historical_bank=checked(stage/(g+'.npz'),first['groups'][g]['earlier_diagnosis'])
        paper_bank=checked(published/(g+'_issued.npz'),second['groups'][g]['bank'])
        classical=checked(conv/'conventional'/(g+'.npz'),physical['groups'][g]['output'])
        files.extend([src,observed,historical_bank,paper_bank,classical])
        with np.load(historical_bank) as b,np.load(paper_bank) as p,np.load(classical) as c:
            for names in (b['ids'],p['ids'],c['ids']):np.testing.assert_equal(names,ids[lab==j])
            for name in ('paired','shuffled','own_source_median','flat'):
                predictions.setdefault('one/'+name,[]).append(b[name])
            predictions.setdefault('one/two_source_median',[]).append(c['forced'])
            predictions.setdefault('quantile/receiving',[]).append(c['receiving_boost'])
            for name in p.files:
                if name!='ids':predictions.setdefault('paper/'+name,[]).append(p[name])
        reports[g]={'one/'+k:v for k,v in first['groups'][g]['cross_fitted_pinball'].items() if k!='receiving_boost'}
        reports[g].update({'paper/'+k:v for k,v in second['groups'][g]['mean_pinball'].items() if k!='receiving_quantile_boost'})
        reports[g]['quantile/receiving']=first['groups'][g]['cross_fitted_pinball']['receiving_boost']
        np.testing.assert_allclose(reports[g]['quantile/receiving'],second['groups'][g]['mean_pinball']['receiving_quantile_boost'],rtol=0,atol=1e-12)
    for name,pieces in predictions.items():
        forecast=np.concatenate(pieces)
        if forecast.ndim==1:loss=calibrated_scores(forecast,target,lab,fold)
        else:
            error=target[:,None]-forecast
            loss=(abs(error)/2+(np.arange(1,10)/10-.5)*error).mean(1)
        for j,g in enumerate(SOURCE):
            maximum=max(maximum,abs(float(np.nanmean(loss[lab==j]))-reports[g][name]))
    if maximum>1e-10:raise ValueError(('Restored p21 score differs',maximum))
    means=period_means();np.testing.assert_allclose(means,second['equation13_period_means'],rtol=0,atol=1e-10)
    inventory={str(p.relative_to(root)):p for p in files}
    for path in stage.rglob('*'):
        if path.is_file() and path.suffix in ('.xml','.npz','.html','.json','.py') and path.name!='recovery.json':
            inventory[str(path.relative_to(root))]=path
    names=['scripts/repeat_p21_historical_driver_recovery.py','tests/test_repeat_p21_historical_driver_recovery.py',
           'scripts/repeat_p21_published_hill.py','tests/test_repeat_p21_published_hill.py','scripts/repeat_p21_probability109_driver.py',
           'tests/test_repeat_p21_probability109_driver.py','scripts/repeat_p21_historical_missingness.py','scripts/repeat_p21_missingness_bounds.py',
           'tests/test_repeat_p21_missingness_bounds.py','docs/repeat_p21_historical_driver_results.md',
           'results/repeat_p21_historical_driver_summary.json','results/repeat_p21_historical_missingness_summary.json',
           'scripts/repeat_p21_probability.py','scripts/repeat_p21_probability109.py','scripts/repeat_p21_probability109_issue.py',
           'scripts/repeat_p21_probability109_originals.py','scripts/repeat_p21_probability_review.py','scripts/repeat_p21_paired_radiation_model.py',
           'scripts/repeat_p53_feedback.py','scripts/repeat_turnover_external_data.py','scripts/repeat_turnover_sparse_source.py']
    inventory.update({'repo/'+n:repo/n for n in names})
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        snapshot=Path(tmp)/'snapshot';snapshot.mkdir();hashes={}
        for name,path in sorted(inventory.items()):
            dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True)
            clone_or_copy(path,dest);hashes[name]=digest(path)
        manifest=snapshot/'release.sha256';manifest.write_text(''.join(f'{h}  {n}\n' for n,h in hashes.items()))
        checksum=digest(manifest);destination=backup/'published_release_copies'/('p21_historical_driver_'+checksum[:12])
        preserve(snapshot,destination,checksum,len(hashes),backup,manifest.name)
    verify_signed_receipt(destination,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for name,h in {**hashes,'release.sha256':checksum}.items():checked(destination/'data'/name,h)
    proof=dict(release=checksum,snapshot=str(destination),files=len(hashes),bytes=sum(p.stat().st_size for p in inventory.values()),
               cells=int(np.isfinite(target).sum()),historical_model_scores=len(predictions)*len(SOURCE),maximum_score_difference=maximum,
               ivp_integrated_period_means=means,upstream_release=old_release['release'])
    save_json(stage/'recovery.json',proof);return proof


if __name__=='__main__':print(recover(*(Path(p).resolve() for p in sys.argv[1:4])))
