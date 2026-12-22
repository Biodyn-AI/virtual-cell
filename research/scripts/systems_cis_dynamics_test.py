"""Study 748. Held-gene predictive assessment against direct and calibrated forecasts."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_cis_dynamics as issue
from scripts import systems_site_cell_score as earlier
from scripts import systems_translation_cell_score as transit
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_comparison import diagnostics
from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import compare, contenders

PLAN = 'b2cc51da506f311cb0755fa7404540052715a2d8d63781d80428ea86deae08a8'
SERIES = ('GSE69822','GSE33538','GSE53405','GSE152409','GSE282654','GSE14987')
PAIRED = {'Weizmann':SERIES[1:3],'OHSU':SERIES[3:5]}
NOMINEE = '747.cis'
NEW = ['747.'+v for v in issue.model.NAMES]
CONTROLS = ['747.'+k for k in ('zero','median','mean','ridge','boost','flat','general_ridge',
                               'general_boost','general_flat','conventional')]


def field(labels):
    if len(labels)!=133 or labels[102:]!=NEW:
        raise ValueError('Different estimates')
    names,spec = build_field(labels)
    g = contenders(labels,spec,102,CONTROLS,[NOMINEE])[NOMINEE]
    a,b = np.array([s[:2] for s in spec]).T
    ix = g.pop('new')
    g['current'] = ix[(a[ix]>=102)&(b[ix]>=102)]
    g['hybrid'] = ix[(a[ix]<102)|(b[ix]<102)]
    return names,spec,g


def repeat(rows):
    return any(r['comparison'] in ('current','field') and r['gain']>0 for r in rows)


def axes(signed,paired):
    return dict(coding=np.ones(len(signed),bool),modeled=signed,
                added=~signed&paired,remaining=~signed&~paired)


def metrics(y,p):
    r = diagnostics(y,p)
    v = np.sign(y[np.isfinite(y)])*np.sign(p[np.isfinite(y)])
    return dict(**r,matched_sign=int((v>0).sum()),opposite=int((v<0).sum()),ties=int((v==0).sum()))


def sums(y,p,chrom,keep,parts,spec):
    present = keep&np.isfinite(y[:,np.concatenate(parts)]).any(1)
    roster = sorted(set(chrom[present]))
    records = []
    for cols in parts:
        ok = keep&np.isfinite(y[:,cols]).any(1)
        records.append(losses(y[ok][:,cols],p[:,ok][:,:,cols],chrom[ok],roster,spec))
    v,n = [np.stack(items) for items in zip(*records,strict=True)]
    return v,n,roster


def contrasts(v,n,labels,individuals,g,draws):
    rows = compare(v,n,labels,len(individuals),{NOMINEE:g},draws,637)[NOMINEE]
    # The unstacked comparison uses the same chromosome draws. Only individual
    # predictions are needed, avoiding a second search through all mixtures.
    k = len(individuals)
    standalone = compare(v[:,:,:k],n,individuals,k,{'747.coupled':{}},draws,637)['747.coupled']
    return rows+[r for r in standalone if r['comparison'] in NEW]


def pass_rule(kiselev,weizmann,constituents):
    return (bool(kiselev and weizmann and constituents)
            and all(r['gain']>0 and r['lower_97_5']>0 and min(r['omissions'])>0
                    for r in (*kiselev,*weizmann))
            and all(r['upper_97_5']>=0 for r in constituents))


def history(root,genes,minutes):
    prior = root/'2026-12-18-systems-rna-filter-test/spec.json'
    if digest(prior)!=transit.SPEC:
        raise ValueError('Changed historical bank')
    folders = {k:Path(v) for k,v in json.loads(prior.read_bytes())['folders'].items()}
    original,clock,store = earlier.bank(folders,earlier.HISTORICAL)
    old = {k:store[k] for k in earlier.benchmarks(store)}
    new = earlier.read_new(folders['625'],earlier.LEGACY,clock,genes)
    new.update(earlier.read_promoters(folders['637'],clock,genes))
    new.update(earlier.cell(folders['661'],clock,genes))
    source = root/'2026-12-18-systems-sequence-cell/issued'
    runs = inventory(source,'d59546f276d904d621c40a05de15e8fb07ce0a4c288308a822500ce64b22cc36',
                     [mode+'.npz' for mode in transit.pooled.MODES])
    for mode in transit.pooled.MODES:
        if mode in ('half_step','zero'):
            continue
        with np.load(runs[mode+'.npz']) as data:
            np.testing.assert_equal(data['genes'],genes)
            np.testing.assert_equal(data['minutes'],sorted(clock,key=clock.get))
            new['731.'+mode] = {'rna':data['rna']}
    for key,scale in earlier.SCALES.items():
        new['731.'+key] = {'rna':scale*new['731.coupled']['rna']}
    labels = [*old,*new]
    if (len(old)!=43 or len(labels)!=102 or len(set(labels))!=102
            or labels[-15:]!=transit.added()[:15]):
        raise ValueError('Incomplete direct roster')
    obs = (genes,minutes,np.zeros((len(genes),len(minutes))))
    _,p,_ = earlier.panels(obs,genes,original,clock,np.arange(len(genes)),old,new,
                           'rna',dict(all=np.ones(len(genes),bool)))['all']
    return labels,p


def read_predictions(root,pin):
    directory = root/'2026-12-18-systems-cis-dynamics'
    files = inventory(directory/'issued',pin,['predictions.npz'])
    release = json.loads((directory/'issued/issued.json').read_bytes())
    code = issue.stamp()
    if (release['study']!=747 or release['source']!=issue.SOURCE or release['nominee']!='cis'
            or release['plan']!=issue.PLAN or release['code']!=code or release['key']!='join'
            or sorted(release['inputs'])!=list('0123')):
        raise ValueError('Changed predictor')
    pairs = {}
    for key,sign in release['inputs'].items():
        folder = directory/('fold'+key)
        inventory(folder,sign,['predictions.npz'])
        note = json.loads((folder/'issued.json').read_bytes())
        if note['code']!=code or note['key']!=key or sorted(note['inputs'])!=issue.parents(int(key)):
            raise ValueError('Wrong outer predictions')
        for pair,value in note['inputs'].items():
            if pair in pairs and pairs[pair]!=value:
                raise ValueError('Inconsistent inner receipt')
            pairs[pair] = value
    if sorted(pairs)!=list(issue.PAIRS):
        raise ValueError('Missing inner fit')
    for key,value in pairs.items():
        inventory(directory/('fold'+key),value,['predictions.npz'])
    with np.load(files['predictions.npz']) as f:
        np.testing.assert_equal(f['names'],issue.model.NAMES)
        predictions = f['log2_change']
        metadata = {k:f[k] for k in ('genes','chromosome','fold','series','minutes')}
    if (predictions.shape!=(31,19301,17) or not np.isfinite(predictions).all()
            or tuple(dict.fromkeys(metadata['series']))!=SERIES):
        raise ValueError('Unrecognized response roster')
    return metadata,predictions


def csv_table(path,rows):
    with path.open('x') as out:
        writer = csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def decisions(reports):
    endpoint = {}
    for key,panel in reports.items():
        by_id = {}
        for rows in panel['runs'].values():
            for r in rows:
                by_id.setdefault(r['model']+'/'+r['comparison'],[]).append(r)
        endpoint[key] = by_id
    panels = ['GSE69822_coding','Weizmann_coding','GSE33538_coding','GSE53405_coding']
    common = set.intersection(*(set(endpoint[k]) for k in panels))
    result = {}
    for label in sorted(common):
        x,y,a,b = [endpoint[k][label] for k in panels]
        result[label] = pass_rule(x,y,a+b)
    return result


def assess(dest,pin):
    if digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_cis_dynamics_test_plan.md')!=PLAN:
        raise ValueError('Assessment plan changed')
    root = dest.parent
    meta,forecasts = read_predictions(root,pin)
    resources()
    controls,direct = history(root,meta['genes'],meta['minutes'])
    individuals = controls+NEW
    labels,spec,g = field(individuals)
    bank = np.concatenate((direct,forecasts))
    del direct,forecasts
    folder = root/'2026-12-18-systems-tf-occupancy/issued'
    evidence = inventory(folder,issue.SOURCE['tf-occupancy'],['occupancy.npz'])
    with np.load(evidence['occupancy.npz']) as f:
        np.testing.assert_equal(meta['genes'],f['genes'])
        masks = axes(f['modeled'],f['paired'].any(1))
    # No assessment access until all forecasts, folds and covariate sources are verified.
    truth = inventory(root/'2026-12-18-systems-egf-folds/issued',issue.SOURCE['egf-folds'],['assessment.npz'])
    with np.load(truth['assessment.npz']) as f:
        for k,v in meta.items():
            np.testing.assert_equal(f[k],v)
        y = f['log2_change']
    if y.shape!=bank.shape[1:] or int(np.isfinite(y).sum())!=271536:
        raise ValueError('Incomplete measurements')
    out = dest/'scores'
    out.mkdir()
    with (out/'direct.npz').open('xb') as f:
        np.savez_compressed(f,names=controls,log2_change=bank[:len(controls)],**meta)
    report = dict(study=748,plan=PLAN,issued=pin,sources=issue.SOURCE,seed=637,
                  names=individuals,methods=len(labels),panels={},direct=digest(out/'direct.npz'))
    table,detail = [],[]
    partition = {s:np.flatnonzero(meta['series']==s) for s in SERIES}
    for axis,keep in masks.items():
        for k,series in {**{k:[k] for k in SERIES},**PAIRED}.items():
            resources()
            endpoint = k+'_'+axis
            cols = [partition[v] for v in series]
            if len(cols)==1:
                for t in (None,*cols[0]):
                    loc = cols[0] if t is None else [t]
                    obs = y[:,loc][keep]
                    for name,p in zip(individuals,bank,strict=True):
                        detail.append(dict(endpoint=endpoint,model=name,
                            minutes='all' if t is None else int(meta['minutes'][t]),
                            **metrics(obs,p[:,loc][keep])))
            values,counts,roster = sums(y,bank,meta['chromosome'],keep,cols,spec)
            path = out/(endpoint+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,chromosome=roster,series=series,counts=counts,values=values)
            panel = dict(series=list(series),chromosomes=roster,totals=digest(path),
                         observations=counts.sum(1).tolist(),runs={})
            for draws in (16384,65536):
                rows = contrasts(values,counts,labels,individuals,g,draws)
                panel['runs'][str(draws)] = rows
                for record in rows:
                    row = dict(endpoint=endpoint,**record)
                    omitted = row.pop('omissions')
                    row.update(omission_min=min(omitted),omission_positive=sum(v>0 for v in omitted))
                    table.append(row)
                    if record['model']==NOMINEE and record['comparison'] in (
                            'field','current','747.general','zero','747.conventional','747.stack_no_dynamic'):
                        print(endpoint,draws,record['comparison'],record['winner'],
                              record['gain_pct'],record['lower_pct_97_5'],record['upper_pct_97_5'],flush=True)
                if not repeat(rows):
                    break
            report['panels'][endpoint] = panel
            print('Saved',endpoint,panel['totals'],flush=True)
    report['decisions'] = decisions(report['panels'])
    report['metrics'] = csv_table(out/'metrics.csv',detail)
    report['summary'] = csv_table(out/'summary.csv',table)
    path = out/'comparisons.json.gz'
    with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
        f.write(json.dumps(report,separators=(',',':'),allow_nan=False).encode())
    print('Complete',digest(path),flush=True)


if __name__=='__main__':
    assess(Path(sys.argv[1]).resolve(),sys.argv[2])
