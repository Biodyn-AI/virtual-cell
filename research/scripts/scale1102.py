"""Measure the contribution of doubling the same-assay sample under unchanged exclusions."""
from pathlib import Path
import json
import sys
import numpy as np
import pyarrow.parquet as pq
from scripts.mask1092 import factors, recover, shared, signatures, families, moment
from scripts.stress1088 import cross_losses, mixture_grid
from scripts.transfer1096 import digest


def split_training(labels, panel, plate, cut):
    held = labels[:,4]==plate
    allowed = ~np.isin(labels[:,0],labels[held,0])
    small = np.flatnonzero(allowed[:cut])
    complete = np.isfinite(panel).all(1)
    if not complete[small].all():
        raise ValueError('Missing original training measurements')
    return small, np.flatnonzero(allowed & complete)


def eligible(labels, panel, train, plate, cut):
    drugs, counts = np.unique(labels[train,1],return_counts=True)
    visible, hidden = np.split(panel,2,axis=1)
    return np.flatnonzero((np.arange(len(labels))>=cut) & (labels[:,4]==plate) &
                          np.isin(labels[:,1],drugs[counts>=2]) &
                          np.isfinite(visible).any(1) & np.isfinite(hidden).any(1))


def inputs(root):
    # Load just the original panels, without selecting on any values in the second batch.
    folder = root/'atlas'
    selected = np.load(folder/'panels.npy')
    atlas = {}
    for key,meta in json.loads((folder/'sources.json').read_text()).items():
        with np.load(folder/Path(key).with_suffix('.npz')) as file:
            atlas.setdefault(meta['team'],[]).append(file['x'])
    teams = [np.vstack(v) for v in atlas.values()]
    sources = root/'acquisition'
    names = np.array(pq.read_table(sources/'gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist())
    records = json.loads((sources/'single_drug_perturbations-v1.0.json').read_text())
    aux,groups = signatures(records,names)
    components,_ = families([r for r in records if r['organism']=='human'])
    groups = np.array([components[k] for k in groups])
    labels,panels,receipts = [],[],{}
    for directory in (root/'tahoe',root/'extra'):
        files = sorted(directory.glob('train-*.npz'))
        if len(files)!=40:
            raise ValueError('Expect exactly 40 shards in each sample')
        for path in files:
            receipts[str(path.relative_to(root))] = digest(path)
            with np.load(path) as f:
                labels.append(f['labels'])
                panels.append(f['response'][:,selected])
        if directory==root/'tahoe':
            cut = sum(map(len,labels))
    rows = np.vstack(labels)
    if len(np.unique(rows,axis=0))!=len(rows) or set(rows[:cut,4])!=set(rows[cut:,4]):
        raise ValueError('Unexpected overlap or plate roster')
    def covariance(genes):
        idx = np.searchsorted(selected,genes)
        np.testing.assert_equal(selected[idx],genes)
        return idx,moment(aux[:,genes].astype(float),groups),shared(teams,idx)
    return rows,np.vstack(panels),cut,covariance,receipts


def issue(root):
    folder = root/'scale'
    folder.mkdir(exist_ok=True)
    labels,panels,cut,covariance,receipts = inputs(root)
    blocks = {}
    for plate in sorted(set(labels[:,4]),key=int):
        with np.load(root/'blocked'/(plate+'.npz')) as f:
            idx,external,atlas = covariance(f['genes'])
            old,original = f['test'],f['train']
        x = panels[:,idx].astype(float)
        small,large = split_training(labels,x,plate,cut)
        new = eligible(labels,x,small,plate,cut)
        q = np.r_[old,new]
        if not len(new) or np.intersect1d(labels[large,0],labels[q,0]).size:
            raise ValueError('Empty block or line leakage')
        forecasts = {}
        for tag,tr in [('small',small),('large',large)]:
            train = x[tr]
            prior = factors(train,external,atlas)
            p = recover(train[:,:512],train[:,512:],x[q,:512],prior)
            forecasts.update({tag+'_'+key:v for key,v in p.items()})
        same = np.array_equal(small,original)
        if same:
            with np.load(root/'individual'/(plate+'.npz')) as f:
                np.testing.assert_allclose(forecasts['small_fixed_complete'][:len(old)],f['fixed_complete'],atol=1.e-10,rtol=0.)
        forecasts['zero'] = np.zeros_like(forecasts['large_fixed_complete'])
        forecasts['row_mean'] = np.repeat(np.nanmean(x[q,:512],axis=1)[:,None],512,axis=1)
        path = folder/(plate+'.npz')
        np.savez_compressed(path,truth=x[q,512:],indices=q,small=small,large=large,**forecasts)
        eligible_extra = (~np.isin(labels[cut:,0],labels[labels[:,4]==plate,0])).sum()
        blocks[plate] = dict(old=len(old),new=len(new),small=len(small),large=len(large),
                             extra_incomplete=int(eligible_extra-len(large)+len(small)),unchanged=same,
                             hash=digest(path))
        print(plate,blocks[plate],flush=True,file=sys.stderr)
    return dict(blocks=blocks,old=cut,additional=len(labels)-cut,files=receipts,methods=list(forecasts))


def overview(panels,names):
    nominee = 'large_fixed_complete'
    labels,w = mixture_grid(names,nominee)
    def compare(loss):
        scores = ((w@loss)*w).sum(1)
        best = scores.argmin()
        mse = dict(zip(names,loss.diagonal()))
        return dict(mse=mse,primary_gain_pct=100*(1-mse[nominee]/mse['small_fixed_complete']),
                    external_gain_pct=100*(1-mse[nominee]/mse['large_fixed_training_only']),
                    best=labels[best],best_mse=scores[best],controls=len(scores),
                    gain_pct=100*(1-mse[nominee]/scores[best]))
    difficult = {'7','8'}
    def average(keys):
        return compare(np.mean([panels[k] for k in sorted(keys)],axis=0))
    per_plate = {k:compare(v) for k,v in panels.items()}
    wins = sum(bool(r['primary_gain_pct']>0) for r in per_plate.values())
    hard,other = average(difficult),average(panels.keys()-difficult)
    return dict(all=average(panels),difficult=hard,other=other,plates=per_plate,improved=wins,
                scaling=bool(wins>=8 and min(hard['primary_gain_pct'],other['primary_gain_pct'])>0))


def score(root):
    proof = json.loads(Path('results/scale1102_issued.json').read_text())
    names = proof['methods']
    panels = {'old':{},'new':{}}
    for plate,record in proof['blocks'].items():
        path = root/'scale'/(plate+'.npz')
        if digest(path)!=record['hash']:
            raise ValueError('Issued forecast changed')
        with np.load(path) as f:
            losses = cross_losses(np.stack([f[k] for k in names]),f['truth'])
        for key,z in zip(panels,np.split(losses,[record['old']]),strict=True):
            panels[key][plate] = z.mean(0)
    return {k:overview(v,names) for k,v in panels.items()}


if __name__=='__main__':
    phase = {'issue':issue,'score':score}[sys.argv[1]]
    print(json.dumps(phase(Path(sys.argv[2])),indent=2,allow_nan=False))
