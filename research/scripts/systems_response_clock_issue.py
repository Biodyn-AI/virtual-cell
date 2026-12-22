"""Study 724. Separate placement, calibration and timing of a protein response."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_ribosome_transit_issue as prior
from scripts.systems_promoters_issue import guard
from vhcell.systems_response_clock import (
    assay, clock_nodes, drive, matched_order, posterior, readout,
)

PLAN = '84d48d2f3cfef95e39a6c83ff29f1ef1c18d6740817c389a0ee507a9d2783d6e'
PARENT = '95ce83ff398835300824fa655fa3c0e0ae7c4e83c7d1bd29b6ddcea654aa9c4c'
CODE = (*prior.CODE,'src/vhcell/systems_response_clock.py','scripts/systems_response_clock_issue.py',
        'tests/test_systems_response_clock.py','tests/test_systems_response_clock_issue.py',
        'scripts/systems_promoters_issue.py')
FIXED = ('original','median','shifted','day','original_shuffle','shifted_shuffle')
LABELS = ('marginal','native_only','means_only','reassigned','no_crowding','common','recalibrated',
          *(f'{name}_{window}' for window in ('24','12') for name in (*FIXED,'marginal')))


def infer(native,sites,raw,complex_status):
    supported = np.isfinite(raw)
    if not supported.any() or (raw[supported]<=0).any():
        raise ValueError('Missing or nonpositive turnover')
    median = float(np.median(raw[supported]))
    order = matched_order(np.isfinite(native),complex_status,supported)
    original = np.where(supported,raw,1440.)
    shifted = np.where(supported,raw*(1440./median),1440.)
    loc,sd = clock_nodes(native,sites,supported)
    native_loc,native_sd = clock_nodes(native,sites,supported,native_only=True)
    return dict(original=original,shifted=shifted,median=np.where(supported,median,1440.),
                day=np.full(len(raw),1440.),original_shuffle=original[order],
                shifted_shuffle=shifted[order],location=loc,sd=sd,order=order,
                native_location=native_loc,native_sd=native_sd,covered=supported)


def refined(cell,c,mean,weight,steps,wait=prior.normal_pressure):
    estimates = []
    for duration in (1440,720):
        wait()
        inlet,_ = drive(cell,mean,duration,steps,True)
        estimates.append(posterior(cell,inlet,c['location'],c['sd']))
    return assay(np.mean(estimates,axis=0),cell.valid,weight)


def project(cell,c,mean,weight,steps,wait=prior.normal_pressure):
    windows,free = {},{}
    for label,duration in [('24',1440),('12',720)]:
        wait()
        inlet,free[label] = drive(cell,mean,duration,steps,True)
        branch = {}
        for k in FIXED:
            wait()
            branch[k] = readout(cell,inlet,c[k])
        for k,loc,sd in [('marginal',c['location'],c['sd']),
                         ('native_only',c['native_location'],c['native_sd']),
                         ('reassigned',c['location'][c['order']],c['sd'][c['order']])]:
            wait()
            branch[k] = posterior(cell,inlet,loc,sd)
        branch['means_only'] = readout(cell,inlet,np.exp2(c['location']))
        del inlet
        wait()
        inlet,free['open_'+label] = drive(cell,mean,duration,steps,False)
        branch['no_crowding'] = posterior(cell,inlet,c['location'],c['sd'])
        windows[label] = branch
        del inlet
    folds = {name:.5*(windows['24'][name]+windows['12'][name]) for name in LABELS[:5]}
    for output,name in [('common','day'),('recalibrated','shifted')]:
        folds[output] = .5*(windows['24'][name]+windows['12'][name])
    for label,branch in windows.items():
        for k in (*FIXED,'marginal'):
            folds[k+'_'+label] = branch[k]
    if tuple(folds)!=LABELS:
        raise ValueError('Unexpected response clock labels')
    return {k:assay(z,cell.valid,weight) for k,z in folds.items()},free


def authenticate(dest,source):
    dossier = json.loads((source/'issued.json').read_bytes())
    if (prior.digest(source/'issued.json')!=PARENT or dossier['study']!=713 or
            prior.digest(dest/'plan.md')!=PLAN):
        raise ValueError('Unrecognized release or plan')
    paths = prior.source_paths(dest.parent)
    if dossier['inputs']!={k:prior.digest(v) for k,v in paths.items()}:
        raise ValueError('Changed 713 inputs')
    if any(prior.digest(prior.REPO/k)!=v for k,v in dossier['code'].items()):
        raise ValueError('Changed 713 code')
    outputs = [dest/'issued'/name for name in ('issued.json','clocks.npz',
              *(site+'.npz' for site in prior.SITES))]
    allowed = [*outputs,*paths.values(),*(prior.REPO/k for k in CODE),
               *(source/(site+'.npz') for site in prior.SITES)]
    sys.addaudithook(guard(allowed))
    return dossier,paths

def issue(dest):
    source = dest.parent/'2026-12-18-systems-ribosome-transit/issued'
    dossier,paths = authenticate(dest,source)
    folder = dest/'issued'
    folder.mkdir()
    report = dict(study=724,plan=PLAN,prior=PARENT,nominee=LABELS[0],names=LABELS,
                  code={k:prior.digest(prior.REPO/k) for k in CODE},programs={},files={})
    for site in prior.SITES:
        prior.normal_pressure()
        genes,cell,mean,weight = prior.inputs(paths,site)
        with np.load(paths['priors.npz']) as ref:
            np.testing.assert_array_equal(ref['sites'],['dalian','munich','madrid','dundee'])
            clocks = infer(ref['native_min'],ref['site_min'],ref['protein_half_min'],cell.complex)
        supported = clocks['covered']
        if supported.sum()!=6758:
            raise ValueError('Different turnover coverage')
        np.testing.assert_array_equal(clocks['original'],cell.protein_half)
        path = folder/'clocks.npz'
        if site==prior.SITES[0]:
            with path.open('xb') as f:
                np.savez_compressed(f,genes=genes,**clocks)
            report['files'][path.name] = prior.digest(path)
            report['observed_median'] = float(np.median(cell.protein_half[supported]))
            report['moved'] = int((clocks['order']!=np.arange(len(genes))).sum())
        else:
            with np.load(path) as check:
                np.testing.assert_equal(genes,check['genes'])
                for k,v in clocks.items():
                    np.testing.assert_array_equal(check[k],v)
        original = source/(site+'.npz')
        if prior.digest(original)!=dossier['files'][original.name]:
            raise ValueError('Changed original trajectory')
        with np.load(original) as f:
            np.testing.assert_equal(f['valid'],cell.valid)
            np.testing.assert_equal(f['genes'],genes)
            old = dict(zip(f['names'],f['protein'],strict=True))
            supply = f['supply']
        steps = dossier['sites'][site]['steps']
        estimates,free = project(cell,clocks,mean,weight,steps)
        gaps = {key:float(abs(estimates[key]-old[label]).max()) for key,label in
                [('original_24','transit'),('original_12','recent'),('day_24','constant_protein')]}
        gaps['supply'] = float(abs(free['24']-supply).max())
        if max(gaps.values())>1.e-8:
            raise ValueError('Prior simulation mismatch '+str(gaps))
        fine = refined(cell,clocks,mean,weight,steps*2)
        precision = float(abs(estimates['marginal']-fine).max())
        if not precision<.001:
            raise ValueError('Insufficient precision')
        z = np.stack(list(estimates.values()))
        if z.shape!=(len(LABELS),19301) or not np.isfinite(z).all() or z[:,~cell.valid].any():
            raise ValueError('Invalid response forecast')
        path = folder/(site+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,valid=cell.valid,names=LABELS,protein=z,
                                supply=np.stack(list(free.values())),supply_names=list(free),minutes=1440)
        report['files'][path.name] = prior.digest(path)
        report['programs'][site] = dict(steps=steps,weight=weight,gaps=gaps,precision=precision,
            affected={k:int((abs(v-estimates['marginal'])>.001).sum()) for k,v in estimates.items()})
        print(site,precision,gaps,flush=True)
    path = folder/'issued.json'
    with path.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print('Issued',prior.digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
