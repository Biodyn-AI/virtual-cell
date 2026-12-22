"""Audit the complete issued field and evaluate within-image predictions in two external laboratories."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_cross_sectional_score import verify_kumo
from scipy.stats import rankdata

from repeat_p21_cross_sectional_score import setup_ranks, bootstrap_correlations
from repeat_p21_external_issue import SITES, NAMES
from repeat_p21_external_source import source_cells
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

NOMINEE='convex_intact'
PAIRS={key:(NOMINEE, other) for key,other in [('phase','convex_clearance_disabled'),
       ('p53','convex_p53_disabled'),('same_size_direct','convex_direct'),('plain','direct_linear')]}
PAIRS.update(phase_native=('native_intact','native_clearance_disabled'),p53_native=('native_intact','native_p53_disabled'))


def freeze(folder):
    files={};roster=None
    for site in SITES:
        packet=folder/(site+'_packet.npz')
        meta=json.loads(packet.with_suffix('.json').read_text())
        if digest(packet)!=meta['packet'] or meta['query_p21_read']:
            raise ValueError(site)
        with np.load(packet) as b:ids,train,fields=b['ids'],b['train_ids'],b['fields']
        values=[];names=[]
        for kind in ('model','kumo_medium','tabicl'):
            public=kind!='model'
            path=(folder/'public' if public else folder)/(site+'_'+kind+'.npz')
            side=path.with_suffix('.json')
            record=json.loads(side.read_text())
            if digest(path)!=record['output' if public else 'sha256'] or meta['packet']!=record['packet'] or record['query_p21_read']:
                raise ValueError((site,kind))
            with np.load(path) as b:
                np.testing.assert_equal(ids,b['ids']);np.testing.assert_equal(train,b['train_ids'])
                n=b['names'].tolist();v=b['values']
                if v.shape!=(len(ids),len(n)) or not np.isfinite(v).all():raise ValueError((site,kind))
                if kind=='kumo_medium':
                    q=b['quantiles']
                    if q.shape!=(len(ids),999):raise ValueError('Missing genuine Kumo quantiles')
                    verify_kumo(q,v[:,n.index('kumo_medium/median')],v[:,n.index('kumo_medium/quantile_average')])
                names.extend(n);values.append(v)
            for fp in (path,side):files[str(fp.relative_to(folder))]=digest(fp)
        if len(set(names))!=NAMES+4 or (roster and names!=roster):raise ValueError('Mismatched competitor roster')
        roster=names
        dest=folder/(site+'_frozen.npz')
        save_npz(dest,dict(ids=ids,fields=fields,names=np.array(names),values=np.column_stack(values)))
        for p in (packet,packet.with_suffix('.json'),dest,folder/(site+'_roster.npz'),folder/(site+'_roster.json')):
            files[p.name]=digest(p)
    for n in ('registration.md','chapel_hill_roster.npz','chapel_hill_roster.json'):files[n]=digest(folder/n)
    save_json(folder/'issue_manifest.json',dict(files=files,roster=roster,nominee=NOMINEE,pairs=PAIRS))


def field_metrics(y,v):
    # Rank and score within a single physical field. A constant forecast has rho zero.
    corr=bootstrap_correlations(np.ones((1,len(y)),int),setup_ranks(y),[setup_ranks(c) for c in v.T])[0]
    percentile=(rankdata(y)-.5)/len(y)
    mae=np.abs(v-percentile[:,None]).mean(axis=0)
    a,b=np.triu_indices(len(y),1)
    concordance=.5+.5*np.mean(np.sign(y[a]-y[b])[:,None]*np.sign(v[a]-v[b]),axis=0)
    return corr,mae,concordance


def harvard_draws(field,wells,count,rng,conditional=False):
    labs=sorted(set(wells));total=np.zeros((count,field.shape[1]))
    picks=np.tile(np.arange(len(labs)),(count,1)) if conditional else rng.integers(len(labs),size=(count,len(labs)))
    for i,well in enumerate(labs):
        group=field[wells==well];rows,slots=np.nonzero(picks==i)
        if len(rows):
            draw=rng.integers(len(group),size=(len(rows),len(group)))
            np.add.at(total,rows,group[draw].mean(axis=1))
    return total/len(labs)


def evaluate(folder,site,endpoint,nominee=NOMINEE,pairs_to_score=PAIRS):
    with np.load(folder/(site+'_frozen.npz')) as b,np.load(endpoint) as measured:
        np.testing.assert_equal(b['ids'],measured['ids'])
        keep=measured['observed'];y=measured['target'][keep];v=b['values'][keep];fields=b['fields'][keep];names=b['names'].tolist()
    by_field={};field_rows=[];well_ids=[]
    for field in sorted(set(fields)):
        rows=fields==field
        if sum(rows)<2 or np.ptp(y[rows])==0:raise ValueError(('Unresolved field rank',site,field))
        metrics=np.asarray(field_metrics(y[rows],v[rows]))
        field_rows.append(metrics);well_ids.append(field.split('/')[0])
        by_field[field]=dict(observed=int(sum(rows)),metrics=metrics.tolist())
    field_rows=np.stack(field_rows);well_ids=np.array(well_ids)
    by_well={well:field_rows[well_ids==well].mean(axis=0) for well in sorted(set(well_ids))}
    corr,mae,conc=np.mean(list(by_well.values()),axis=0)
    chosen=names.index(nominee);alt=np.setdiff1d(np.arange(len(names)),[chosen]);best=alt[np.argmax(corr[alt])]
    rng=np.random.default_rng(8805 if site=='harvard' else 8806)
    if site=='zurich':
        ys=setup_ranks(y);xs=[setup_ranks(col) for col in v.T]
    def draws(n,conditional=False):
        if site=='harvard':return harvard_draws(field_rows[:,0],well_ids,n,rng,conditional)
        weights=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=n)
        return bootstrap_correlations(weights,ys,xs)
    boot=np.vstack([draws(32) for _ in range(128)])
    ci=lambda a:np.percentile(a,[2.5,97.5],axis=0)
    limits=ci(boot);gains=ci(boot[:,chosen,None]-boot)
    methods={name:dict(spearman=float(corr[j]),rank=int(1+sum(corr>corr[j]+1e-13)),percentile_mae=float(mae[j]),
             concordance=float(conc[j]),confidence_95=limits[:,j].tolist(),nominee_minus_method_95=gains[:,j].tolist())
             for j,name in enumerate(names)}
    pairs={}
    for name,(on,off) in pairs_to_score.items():
        i,j=names.index(on),names.index(off)
        pairs[name]=dict(on=on,off=off,gain=float(corr[i]-corr[j]),confidence_95=ci(boot[:,i]-boot[:,j]).tolist())
    row=dict(issued=len(keep),observed=len(y),nominee=nominee,rank=methods[nominee]['rank'],spearman=float(corr[chosen]),
             strongest=names[best],gain=float(corr[chosen]-corr[best]),reselected_95=ci(boot[:,chosen]-boot[:,alt].max(axis=1)).tolist(),
             bootstrap_unit='wells and nested fields' if site=='harvard' else 'nuclei within one field',methods=methods,
             pairs=pairs,method_order=names,metric_order=['spearman','percentile_mae','concordance'],fields=by_field,
             wells={k:value.tolist() for k,value in by_well.items()},endpoint=digest(endpoint))
    if site=='harvard':
        conditional=np.vstack([draws(32,True) for _ in range(128)])
        row['within_recorded_wells_reselected_95']=ci(conditional[:,chosen]-conditional[:,alt].max(axis=1)).tolist()
    return row,draws


def score(folder):
    manifest=folder/'issue_manifest.json'
    receipt=json.loads((folder/'issue_restore.json').read_text())
    if receipt['issue_manifest']!=digest(manifest):raise ValueError('Unverified external predictions')
    for n,checksum in json.loads(manifest.read_text())['files'].items():
        if digest(folder/n)!=checksum:raise ValueError(n)
    rows={};draw_functions={}
    for site in SITES:
        roster = json.loads((folder/(site+'_roster.json')).read_text())
        source = folder.parent/'sources_followup/barr_model/optical_sources'/roster['source']
        if digest(source) != roster['source_sha256']:
            raise ValueError('Receiving measurement file changed before scoring')
        with np.load(folder/(site+'_frozen.npz')) as b:ids=b['ids'];keys=[key[len(site)+1:] for key in ids]
        _,actual=source_cells(folder,site,set(keys))
        if set(actual)!=set(keys):raise ValueError('Incomplete p21 outcome identities')
        y=np.array([actual[key] for key in keys]);endpoint=folder/(site+'_outcomes.npz')
        save_npz(endpoint,dict(ids=ids,target=y,observed=np.isfinite(y)))
        rows[site],draw_functions[site]=evaluate(folder,site,endpoint)
    if all(v['gain']>1e-13 for v in rows.values()):
        threshold=.05/(88*89)
        for site,row in rows.items():
            idx=row['method_order'].index(NOMINEE);rivals=np.setdiff1d(np.arange(len(row['method_order'])),[idx]);gaps=[]
            for _ in range(1048576//64):
                draw=draw_functions[site](64);gaps.append(draw[:,idx]-draw[:,rivals].max(axis=1))
            delta=np.concatenate(gaps)
            row['familywise']=dict(draws=len(delta),threshold=threshold,p_nonpositive=float((1+sum(delta<=0))/(1+len(delta))),
                                   lower=float(np.quantile(delta,threshold)))
    save_json(folder/'held_results.json',dict(family=88,nominee=NOMINEE,issue=digest(manifest),groups=rows))


if __name__=='__main__':
    mode,folder=sys.argv[1:];{'freeze':freeze,'score':score}[mode](Path(folder))
