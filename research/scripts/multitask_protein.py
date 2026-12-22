"""Cross-laboratory CCLE landmark to ProCan abundance benchmark."""
import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, stats

SALT = 'multi-protein-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def batch_split(batches):
    order = sorted(set(batches), key=lambda x: hashlib.sha256(f'{SALT}/{x}'.encode()).digest())
    tests = set(order[::3])
    folds = {batch: i % 4 for i, batch in enumerate(b for b in order if b not in tests)}
    return np.isin(batches, list(tests)), np.array([folds.get(batch, -1) for batch in batches])


def select_panel(x, y, xids, yids, budget):
    xgood = (np.isfinite(x).mean(0) >= .98) & (np.nanstd(x, axis=0) > 1e-8)
    ygood = (np.isfinite(y).mean(0) >= .98) & (np.nanstd(y, axis=0) > 1e-8)
    shared = sorted(set(xids[xgood]) & set(yids[ygood]))
    if len(shared) < budget:
        raise ValueError('Insufficient high-coverage shared proteins')
    lookup = {name:i for i, name in enumerate(xids)}
    columns = np.array([lookup[name] for name in shared])
    standardized = np.nan_to_num((x[:, columns] - np.nanmean(x[:, columns], axis=0)) / np.nanstd(x[:, columns], axis=0))
    _, _, pivot = linalg.qr(standardized, mode='economic', pivoting=True)
    pilot = columns[pivot[:budget]]
    target = (np.isfinite(y).mean(0) >= .80) & (np.nanstd(y, axis=0) > .1)
    return pilot, np.flatnonzero(target & ~np.isin(yids, xids[pilot]))


def prepare(folder):
    import pandas as pd
    src = folder/'source'
    for name, md5 in [('procan8498.tsv','940812e0362385ee5219166053201062'), ('procan-metadata.tsv','21407e29046d77f42b4f39298ffee7f2')]:
        with (src/name).open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() != md5:
                raise ValueError(f'Original deposit checksum mismatch for {name}')
    ccle = pd.read_csv(src/'ccle.csv.gz').set_index('Uniprot_Acc')
    ccle = ccle.loc[~ccle.index.duplicated(keep=False) & ccle.index.notna()]
    cols = [c for c in ccle if re.fullmatch(r'.+_TenPx\d+',c)]
    samples = pd.DataFrame([c.rsplit('_', 1) for c in cols], columns=['CCLEName','Batch'], index=cols)
    samples['column'] = cols
    samples = samples.drop_duplicates('CCLEName', keep=False)
    sanger = pd.read_csv(src/'procan-metadata.tsv', sep='\t')[['Project_Identifier','SIDM']].rename(columns={'SIDM':'SangerModelID'})
    meta = pd.read_csv(src/'Model.csv')
    meta = meta[meta.EngineeredModel.isna() & (meta.ModelType == 'Cell Line')].dropna(subset=['CCLEName','SangerModelID','PatientID','OncotreeLineage'])
    meta = meta.drop_duplicates('CCLEName', keep=False).drop_duplicates('SangerModelID', keep=False)
    paired = meta.merge(samples, on='CCLEName', validate='one_to_one').merge(sanger, on='SangerModelID', validate='one_to_one')
    paired = paired.sort_values('ModelID').drop_duplicates('PatientID')
    paired = paired.reset_index(drop=True)
    procan = pd.read_csv(src/'procan8498.tsv', sep='\t').set_index('Project_Identifier')
    procan.columns = [s.split(';')[0] for s in procan]
    procan = procan.loc[:,~procan.columns.duplicated(keep=False)]
    x = ccle[paired.column].to_numpy(dtype=float).T
    y = procan.loc[paired.Project_Identifier].to_numpy(dtype=float)
    xids, yids = np.asarray(ccle.index,dtype=str), np.asarray(procan.columns,dtype=str)
    batches = paired.Batch.to_numpy(dtype=str)
    held, folds = batch_split(batches)
    pilot, targets = select_panel(x[~held], y[~held], xids, yids, 64)
    keep = held & (np.isfinite(x[:,pilot]).mean(1) >= .90)
    t = paired.OncotreeLineage.to_numpy(dtype=str)
    patient = paired.PatientID.to_numpy(dtype=str)
    if set(patient[~held]) & set(patient[keep]):
        raise ValueError('Donor split overlaps')
    folder.mkdir(exist_ok=True,parents=True)
    train = dict(x=x[~held][:,pilot], y=y[~held][:,targets], xtest=x[keep][:,pilot],
                 tissue=t[~held], test_tissue=t[keep], folds=folds[~held], batches=batches[~held],
                 test_batches=batches[keep], groups=patient[~held], test_groups=patient[keep],
                 landmarks=xids[pilot], targets=yids[targets])
    np.savez_compressed(folder/'training_inputs.npz', **train)
    # Reserve non-landmark TMT measurements solely for an experimental agreement calculation.
    positions = {a:i for i,a in enumerate(xids)}
    matched = [(i,positions[a]) for i,a in enumerate(yids[targets]) if a in positions]
    ref = np.full((sum(keep),len(targets)),np.nan)
    ri, xi = map(list,zip(*matched))
    ref[:,ri] = x[keep][:,xi]
    np.savez_compressed(folder/'withheld_measurements.npz', y=y[keep][:,targets], experimental_ccle=ref)
    paired['group'] = np.where(held, np.where(keep, 'held', 'insufficient_pilot'), 'train')
    paired[['ModelID','PatientID','SangerModelID','CCLEName','Batch','OncotreeLineage','group']].to_csv(folder/'cohort.tsv',sep='\t',index=False)
    receipt = {'originals':{f.name:sha(f) for f in sorted(src.iterdir()) if f.is_file()},
               'inputs':sha(folder/'training_inputs.npz'),'measurements':sha(folder/'withheld_measurements.npz'),
               'matched_donors':len(paired), 'training_donors':int(sum(~held)), 'test_donors':int(sum(keep)),
               'failed_coverage':int(sum(held & ~keep)), 'batches':[len(set(batches[~held])),len(set(batches[keep]))],
               'landmarks':len(pilot), 'targets':len(targets), 'test_tissues':len(set(t[keep]))}
    (folder/'cohort_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'originals'}),flush=True)


def base_forecasts(x, y, tissue, xtest, test_tissue):
    xm, xs = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    x = np.nan_to_num((x-xm)/np.maximum(xs,1e-8))
    xtest = np.nan_to_num((xtest-xm)/np.maximum(xs,1e-8))
    ym = np.nanmean(y,axis=0)
    centered = np.nan_to_num(y-ym)
    centered /= np.maximum(np.isfinite(y).mean(0),.5)
    predictions = {'median':np.broadcast_to(np.nanmedian(y, axis=0),(len(xtest),y.shape[1]))}
    match = (test_tissue[:,None] == tissue).astype(float)
    predictions['tissue_shrink8'] = ym + match@centered/(match.sum(1,keepdims=True)+8)
    linear = x@x.T / x.shape[1]
    between = xtest@x.T / x.shape[1]
    d = np.maximum(0,np.diag(linear)[:,None]+np.diag(linear)-2*linear)
    dnew = np.maximum(0,(xtest**2).mean(1)[:,None]+np.diag(linear)-2*between)
    # Historical mean fills missing targets after centering. Scale by measured training fraction.
    sort = np.argsort(dnew, axis=1)
    for k in (3,10,30):
        predictions[f'neighbors_{k}'] = ym + centered[sort[:,:k]].mean(axis=1)
    width = np.median(d[np.triu_indices(len(x),1)])
    kernels = [('ridge',linear,between),('ridge_tissue',linear+.5*(tissue[:,None]==tissue),between+.5*match)]
    for w in (.5, 1, 2):
        kernels.append((f'gaussian_{w:g}',np.exp(-d/(w*width)),np.exp(-dnew/(w*width))))
    for name, ktrain, ktest in kernels:
        w, v = linalg.eigh(ktrain)
        vy = v.T@centered
        for a in (.1, 1, 4):
            predictions[f'{name}_a{a:g}'] = ym + (ktest@v/(np.maximum(w,0)+a))@vy
    return {k:np.asarray(p, dtype='float32') for k,p in predictions.items()}


def choose_weights(predictions, observed):
    # A pooled convex least-squares fit supplies the default. Each protein can shrink
    # toward its best single constituent, with 100 pseudo-observations supporting the pool.
    means = np.nanmean(observed, axis=0)
    scales = np.maximum(np.nanstd(observed,axis=0),1e-8)
    y = (observed-means)/scales
    p = (np.asarray(predictions,dtype=float)-means)/scales
    err = np.nan_to_num(p-y[None])
    flat = err.reshape(len(p), -1)
    gram = flat@flat.T / np.isfinite(y).sum()
    start = np.ones(len(p))/len(p)
    sol = optimize.minimize(lambda w:w@gram@w,start,jac=lambda w:2*gram@w,
                            bounds=[(0.,1.)]*len(p), constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
                            method='SLSQP',options={'ftol':1e-11,'maxiter':250})
    if not sol.success:
        raise RuntimeError(sol.message)
    w = np.maximum(sol.x,0)
    w /= w.sum()
    pooled_err = np.einsum('m,mnt->nt',w,err)
    best = (err**2).sum(axis=1).argmin(axis=0)
    candidate = err[best,:,np.arange(y.shape[1])].T - pooled_err
    ss = (candidate**2).sum(axis=0)
    shrink = np.isfinite(y).sum(axis=0)/(np.isfinite(y).sum(axis=0)+100)
    shift = shrink * np.clip(-(candidate*pooled_err).sum(axis=0)/np.maximum(ss,1e-12),0,1)
    by_target = w[:,None]*(1-shift[None])
    by_target[best,np.arange(len(best))] += shift
    return w, by_target


def train(stream, output):
    from vhcell.landmark_transfer import fit_landmark_transfer
    with np.load(stream, allow_pickle=False) as z:
        a = dict(z)
    x,y,t,folds = a['x'],a['y'],a['tissue'],a['folds']
    pred = base_forecasts(x,y,t,a['xtest'],a['test_tissue'])
    names = list(pred)
    oof = np.empty((len(names),len(y),y.shape[1]),dtype='float32')
    for f in np.unique(folds):
        mask = folds == f
        pp = base_forecasts(x[~mask],y[~mask],t[~mask],x[mask],t[mask])
        for i,name in enumerate(names):
            oof[i,mask] = pp[name]
    pooled, individual = choose_weights(oof, y)
    stack = np.stack(list(pred.values()))
    pred['protein_stack_pool'] = np.einsum('m,mnt->nt',pooled,stack).astype('float32')
    pred['protein_stack_adaptive'] = np.einsum('mt,mnt->nt',individual,stack).astype('float32')
    # Whole multiplex batches contain disjoint families and preserve the TMT normalization group.
    model = fit_landmark_transfer(x,y,a['batches'])
    pred['shared_landmark'] = model.predict(a['xtest']).astype('float32')
    np.savez_compressed(output, **pred)


def order_accuracy(predicted, actual, tissues):
    total = np.zeros(actual.shape[1])
    compared = np.zeros(actual.shape[1])
    for i in range(len(tissues)-1):
        peers = np.where(tissues[i+1:] == tissues[i])[0] + i + 1
        if not len(peers):
            continue
        observed = actual[i] - actual[peers]
        margin = predicted[i] - predicted[peers]
        valid = np.isfinite(observed) & np.isfinite(margin) & (observed != 0)
        total += np.where(valid, (margin*observed > 0) + .5*(margin == 0), 0).sum(axis=0)
        compared += valid.sum(axis=0)
    return float(np.mean(total[compared>0]/compared[compared>0]))


def median_corr(a,b):
    # Rank flat or extremely sparse reference profiles only when they define a correlation.
    corrs = []
    for j in range(a.shape[1]):
        good = np.isfinite(a[:,j]) & np.isfinite(b[:,j])
        if good.sum() >= 5 and np.ptp(a[good,j]) and np.ptp(b[good,j]):
            corrs.append(stats.spearmanr(a[good,j],b[good,j]).statistic)
    return {'rho':float(np.median(corrs)) if corrs else None,'proteins':len(corrs)}


def bootstrap(losses, batches, model, alternatives):
    unique = np.unique(batches)
    counts = np.array([(batches==b).sum() for b in unique])
    sums = np.stack([losses[:,batches==b].sum(1) for b in unique],axis=1)
    rng = np.random.default_rng(7635)
    w = rng.multinomial(len(unique),[1/len(unique)]*len(unique),2000)
    draws = (sums@w.T)/(counts@w.T)
    deltas = draws[alternatives].min(axis=0)-draws[model]
    return np.quantile(deltas,[.025,.975]).tolist()


def score(folder, target):
    seal=json.loads((folder/'forecast_seal.json').read_text())
    for name in ('training_inputs.npz','forecasts.npz','withheld_measurements.npz'):
        if sha(folder/name) != seal[name]:
            raise ValueError('Saved files differ from scoring seal')
    a=np.load(folder/'training_inputs.npz')
    r=np.load(folder/'withheld_measurements.npz')
    p=np.load(folder/'forecasts.npz')
    y=r['y']
    sd=np.nanstd(a['y'],axis=0)
    t=a['test_tissue']
    names=p.files
    losses=np.stack([np.nanmean(np.abs(p[n]-y)/sd,axis=1) for n in names])
    raw=[float(np.nanmean(np.nanmean(np.abs(p[n]-y),axis=1))) for n in names]
    summary={n:{'standardized_mae':float(losses[i].mean()),'raw_mae':raw[i]} for i,n in enumerate(names)}
    base=[i for i,n in enumerate(names) if not n.startswith('protein_stack') and n!='shared_landmark']
    best=min(base,key=lambda k:losses[k].mean())
    fittest=min(range(len(names)),key=lambda k: losses[k].mean())
    # Same-tissue derangement moves entire predictions, preserving tissue and protein distribution.
    donor_matches=np.arange(len(t))
    exchange=np.zeros(len(t),dtype=bool)
    for tissue in np.unique(t):
        ids=np.flatnonzero(t==tissue)
        if len(ids)>1:
            donor_matches[ids]=np.roll(ids,1)
            exchange[ids]=True
    for name in set([names[best],names[fittest],'shared_landmark','protein_stack_pool','protein_stack_adaptive','median','tissue_shrink8']):
        pred=p[name]
        i=names.index(name)
        swaps=np.nanmean(np.abs(pred[donor_matches]-y)/sd,axis=1)
        supported=np.flatnonzero(exchange)
        donor_baselines=[j for j in base if j!=i]
        all_others=[j for j in range(len(names)) if j!=i]
        summary[name].update({'median_protein_correlation':median_corr(pred,y),
                              'within_tissue_order_accuracy':order_accuracy(pred,y,t),
                              'same_tissue_derangement_loss_increase':float(np.mean(swaps[supported]-losses[i,supported])),
                              'same_tissue_derangement_ci95':bootstrap(np.stack([losses[i,supported],swaps[supported]]),a['test_batches'][supported],0,[1]),
                              'versus_best_base_ci95':bootstrap(losses,a['test_batches'],i,donor_baselines),
                              'versus_best_other_ci95':bootstrap(losses,a['test_batches'],i,all_others)})
    report={'cohort':json.loads((folder/'cohort_receipt.json').read_text()),'forecast_seal':seal,
            'finite_outcomes':int(np.isfinite(y).sum()),'exchangeable_donors':int(exchange.sum()),
            'same_tissue_pairs':sum(int(sum(t==tissue)*(sum(t==tissue)-1)//2) for tissue in np.unique(t)),
            'strongest_single':names[best],'minimum_mae':names[fittest],
            'actual_cross_lab_same_protein':median_corr(r['experimental_ccle'],y),'methods':summary}
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','train','stream-train','seal','score'])
    parser.add_argument('folder', type=Path, nargs='?')
    parser.add_argument('--out',type=Path)
    opt=parser.parse_args()
    folder=opt.folder
    if opt.stage=='stream-train':
        output=io.BytesIO()
        train(io.BytesIO(sys.stdin.buffer.read()),output)
        sys.stdout.buffer.write(output.getvalue())
    elif opt.stage=='prepare':
        prepare(folder)
    elif opt.stage=='train':
        with (folder/'forecasts.npz').open('wb') as out:
            train(folder/'training_inputs.npz',out)
    elif opt.stage=='seal':
        paths=['training_inputs.npz','forecasts.npz','withheld_measurements.npz']
        seal={n:sha(folder/n) for n in paths}
        seal['analysis_code']=sha(__file__)
        (folder/'forecast_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    else:
        score(folder,opt.out or folder/'scores.json')


if __name__=='__main__':
    main()
