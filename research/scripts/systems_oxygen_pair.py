"""Study 772. Evaluate one preselected pair and 770 against every other forecast."""
import argparse

import numpy as np

from scripts import systems_oxygen_test as assay
from scripts.systems_polysomes_context_score import _weights, SEED
from scripts.systems_serum_reader import REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, verify, write
from vhcell.systems_field import build_field


PAIR = '50%:regional_core+regional_mixed'
FOCAL = ('regional',PAIR)
Q = [.00625,.0125,.025,.975,.9875,.99375]
PLAN = 'docs/repeat_systems_oxygen_pair_plan.md'
PLAN_PIN = '62a316a8d73f48bc4a3da295d4f73ecb2e2d6b2a1be6f8538f5f8a081b0f10d9'
ALPHA = .05/(772*773*2)
ROOT = assay.BASE/'2026-12-18-systems-oxygen-pair'


def _groups(labels, names, spec, k):
    mask = np.arange(len(names))!=names.index(k)
    single = np.arange(len(names))<len(labels)
    historical = np.array([max(i,j)<161 for i,j,_ in spec])
    sets = dict(field=mask,singles=mask & single,pairs=mask & ~single,earlier=mask & historical)
    for name in (*FOCAL,'regional_core','regional_mixed','assay_only','assay_alone','688.zero'):
        if name != k:
            sets[name] = np.arange(len(names))==names.index(name)
    return sets


def _intervals(selected, others):
    gains = others-selected[:,None]
    percentage = np.divide(100.*gains,others,out=np.full_like(gains,np.nan),where=others>0)
    return np.quantile(gains,Q,axis=0),np.quantile(percentage,Q,axis=0)


def compare(labels,names,spec,sums,counts,weights,chunk=64):
    """Stream rivals once, using the same paired draws for both prespecified nominees."""
    n,m = len(counts),len(names)
    if (build_field(labels)!=(names,spec) or not set(FOCAL)<=set(names)
            or sums.shape!=(n,m) or not np.isfinite(sums).all() or (sums<0).any()
            or np.min(counts)<=0 or weights.shape[1]!=n or np.any(weights<0)
            or not np.all(weights.sum(1)==n)):
        raise ValueError('Changed panel, weights or labels')
    masks = {k:_groups(labels,names,spec,k) for k in FOCAL}
    fixed = {k:{col:np.full((len(Q),m),np.nan) for col in ('absolute','percentage')}
             for k in FOCAL}
    best = {k:{group:np.full(len(weights),np.inf) for group in masks[k]} for k in FOCAL}
    denom = weights @ counts
    point = sums.sum(0)/counts.sum()
    omitted = np.stack([sums[np.arange(n)!=i].sum(0)/(counts.sum()-counts[i]) for i in range(n)])
    chosen = {k:weights @ sums[:,names.index(k)]/denom for k in FOCAL}
    for lo in range(0,m,chunk):
        part = slice(lo,min(lo+chunk,m))
        errors = (weights @ sums[:,part])/denom[:,None]
        for k in FOCAL:
            absolute,percentage = _intervals(chosen[k],errors)
            fixed[k]['absolute'][:,part] = absolute
            fixed[k]['percentage'][:,part] = percentage
            for group,mask in masks[k].items():
                if mask[part].any():
                    values = errors[:,mask[part]]
                    np.minimum(best[k][group],values.min(1),out=best[k][group])
    output = {}
    for k in FOCAL:
        j = names.index(k)
        for array in fixed[k].values():
            array[:,j] = np.nan
        output[k] = {}
        for group,mask in masks[k].items():
            subset = np.flatnonzero(mask)
            winner = subset[point[subset].argmin()]
            omit = subset[omitted[:,subset].argmin(1)]
            gains = omitted[np.arange(n),omit]-omitted[:,j]
            absolute,percentage = _intervals(chosen[k],best[k][group][:,None])
            if not np.isfinite(percentage).all() or point[winner]<=0:
                raise ValueError('Undefined relative gain')
            output[k][group] = dict(rivals=len(subset),winner=names[winner],
                loss=float(point[j]),rival_loss=float(point[winner]),gain=float(point[winner]-point[j]),
                gain_pct=float(100.*(point[winner]-point[j])/point[winner]),
                omissions=gains.tolist(),omit_winner=[names[i] for i in omit],
                absolute=absolute[:,0].tolist(),percentage=percentage[:,0].tolist())
    return output,fixed


def decision(first,second):
    passes = dict.fromkeys(FOCAL,True)
    for panel in (first,second):
        runs = panel['runs']
        lead = any(runs[0]['summary'][k]['field']['gain']>0 for k in FOCAL)
        require([r['draws'] for r in runs]==([16384,65536] if lead else [16384]),
                'Incomplete comparison schedule')
        for r in runs:
            for k in FOCAL:
                row = r['summary'][k]['field']
                values = np.asarray([row['gain'],row['absolute'][0],*row['omissions']])
                passes[k] &= bool(np.isfinite(values).all() and (values>0).all())
    return passes


def inputs():
    files = [PLAN,'scripts/systems_oxygen_pair.py','tests/test_systems_oxygen_pair.py',
             'scripts/systems_oxygen_test.py','scripts/systems_polysomes_context_score.py',
             'src/vhcell/systems_field.py']
    require(sha(REPO/PLAN)==PLAN_PIN,'Pair plan changed')
    return dict(study=772,protocol=PLAN_PIN,assessment_protocol=assay.PLAN_PIN,
                files={k:sha(REPO/k) for k in files},nominees=list(FOCAL),q=Q,seed=SEED)


def evaluate(source,dest,pin,synthetic,lock):
    """Use only the authenticated 770 score packets. No forecast training or raw labels."""
    complete = receipt(source/'decisions.json',pin)
    require(complete['study']==770 and complete['synthetic'] is synthetic
            and complete['protocol']==assay.PLAN_PIN
            and list(complete['panels'])==list(assay.panels(synthetic)),'Incorrect assessment')
    forecasts = source.parent/('synthetic' if synthetic else 'predictions')
    release = receipt(forecasts/'frozen.json',complete['frozen'])
    require(release['lock']==lock and release['synthetic'] is synthetic,'Unrecognized assay lock')
    dest.mkdir()
    panels = {}
    for key,tag in complete['panels'].items():
        normal_pressure()
        folder = source/key
        report = receipt(folder/'summary.json',tag)
        require(report['plan']==assay.scorer.PLAN,'Scoring algorithm mismatch')
        verify(folder,report['files'])
        field = receipt(folder/'field.json',report['files']['field.json'])
        labels = field['labels']
        names,spec = build_field(labels)
        require(labels==assay.METHODS and names==field['names'] and len(names)==44807
                and [list(t) for t in spec]==field['spec'],'Unexpected forecast order')
        with np.load(folder/'losses.npz') as stats:
            sums,counts = stats['sums'],stats['counts']
            np.testing.assert_array_equal(stats['chromosomes'],report['chromosomes'])
            np.testing.assert_allclose(sums.sum(0)/counts.sum(),stats['points'],rtol=1.e-13)
        out = dest/key
        out.mkdir()
        runs,serial = [],{}
        for method in FOCAL:
            i = names.index(method)
            serial[method] = assay.sensitivity(np.delete(sums,i,axis=1)-sums[:,[i]],counts,ALPHA)
        # Rehearse on the entire model field with short draws. Exhaustive
        # enumeration of toy chromosome draws separately tests both tails.
        for n in ([256] if synthetic else [16384,65536]):
            weights = _weights(len(counts),n)
            summary,fixed = compare(labels,names,spec,sums,counts,weights)
            packet = out/f'limits_{n}.npz'
            arrays = {f'{i}_{name}':v for i,k in enumerate(FOCAL) for name,v in fixed[k].items()}
            with packet.open('xb') as f:
                np.savez_compressed(f,**arrays)
            runs.append(dict(draws=n,summary=summary,file=packet.name,pin=sha(packet)))
            if not any(summary[k]['field']['gain']>0 for k in FOCAL):
                break
        panels[key] = dict(source=tag,serial=serial,runs=runs)
        write(out/'summary.json',panels[key])
        print(key,[r['draws'] for r in runs],flush=True)
    decisions = None if synthetic else decision(*(panels[s+'_primary'] for s in assay.SITES))
    return write(dest/'decisions.json',dict(study=772,protocol=PLAN_PIN,synthetic=synthetic,
                 assessment=pin,study770_lock=lock,decisions=decisions,
                 panels={n:sha(dest/n/'summary.json') for n in panels}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['rehearse','preflight','score'])
    cli.add_argument('--assay',required=True)
    cli.add_argument('--lock')
    cli.add_argument('--pin')
    args = cli.parse_args()
    approval = assay.preflight(args.assay)
    spec = inputs()
    spec['assay'] = args.assay
    source = assay.ROOT/'synthetic-score'
    synthetic = approval['rehearsal']['synthetic-score/decisions.json']
    if args.stage=='rehearse':
        spec['rehearsal'] = evaluate(source,ROOT/'synthetic-score',synthetic,True,None)
        return write(ROOT/'lock.json',spec)
    spec['rehearsal'] = sha(ROOT/'synthetic-score/decisions.json')
    require(receipt(ROOT/'lock.json',args.lock)==spec,'Pair criteria changed')
    if args.stage=='preflight':
        return args.lock
    return evaluate(assay.ROOT/'assessment',ROOT/'assessment',args.pin,False,args.assay)


if __name__=='__main__':
    print(main())
