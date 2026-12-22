"""Lock, issue and compare the two independent MCF7 acquisitions in that order."""
from argparse import ArgumentParser
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn
import xgboost

from scripts import systems_polysomes_context as study
from scripts import systems_polysomes_context_issue as model
from scripts import systems_polysomes_context_score as scorer
from scripts import systems_polysomes_staging as stage
from scripts.systems_cell_issue import REPO
from scripts.systems_promoters_score import normal_pressure
from vhcell.systems_field import _summaries
from vhcell.systems_polysomes_context import FAMILIES, LEGACY, MODES, split_axis

PLAN = 'f408def2d4f6a34a1456c48a09ba17b25167c34e343effd5df338fe764ebb388'
SITES = ('Trento','Brown')
FILES = [
    *('docs/repeat_systems_polysomes_'+name+'_plan.md' for name in
      ('context_test','context','context_score','acquire','staging','platform','roster')),
    'docs/repeat_systems_estradiol_plan.md','docs/repeat_systems_architecture_plan.md',
    *('scripts/systems_polysomes_'+name+'.py' for name in
      ('acquire','context','context_test','context_issue','context_score','shift','staging','platform')),
    *('scripts/systems_'+name+'.py' for name in
      ('cell_issue','setpoint_issue','promoters_score','proteostasis_issue','elongation_issue')),
    *('src/vhcell/systems_'+name+'.py' for name in
      ('polysomes_context','setpoint','field','comparison')),
]
MODULES = ('polysomes-staging','polysomes-platform','polysomes-roster','estradiol',
           'architecture','polysomes','atlas')
DATA = '2026-12-18-systems-polysomes-frozen-data'
MODEL = '2026-12-18-systems-polysomes-context'
FOCAL = ('integrated','704.recruitment','696.joint')
ABLATIONS = ('no_network','no_estradiol','no_architecture','shuffled','assay_only')


def ordered_names(external):
    names = [*external,'integrated','direct_tree','mean_tree','direct_linear','xgb','randomized',
             'two_arm','smooth','rotation',*('graph_'+k for k in FAMILIES),
             *('696.'+k for k in LEGACY),'convex','linear_stack','no_network',*MODES[1:]]
    if (len(names)!=146 or len(set(names))!=146 or not set(FOCAL)<=set(names)
            or len(study.groups_for(names)['original'])!=103):
        raise ValueError('Bad method list')
    return names


def settings():
    return [(s,p,c) for shared in (True,False) for c in ('training','platform')
            for s in SITES for p in (('common' if shared else s.lower()),)]


def tag(setting):
    return '_'.join(setting)


def truth(packet,panel,center):
    """Assessment only. Independent comparison to the omitted index pair."""
    chrom = packet['chromosome'][packet[panel]]
    levels = packet['levels'][packet[panel]]
    groups = split_axis(chrom)
    target = np.full(levels.shape[:2],np.nan)
    held = np.full_like(target,np.nan)
    for i in range(4):
        mask = groups==i
        labels = set(chrom[mask])
        answers = stage.answers(packet,panel,labels,center=center)
        np.testing.assert_array_equal(answers['test_idx'],np.flatnonzero(packet[panel])[mask])
        target[mask] = answers['y']
        ref = levels[mask]
        if center=='training':
            ref = ref-np.median(levels[~mask],axis=0)
        diff = ref[:,:,1]-ref[:,:,0]
        held[mask] = diff[:,:,1]-diff[:,:,0]
    if not np.isfinite(target).all() or not np.isfinite(held).all():
        raise ValueError('Incomplete evaluation')
    return target,held


def reference(y,replicate,chrom,schedules):
    """Test the omitted measurement against zero using the registered bootstrap."""
    keys = np.unique(chrom)
    n = len(keys)
    errors = np.column_stack((abs(y-replicate).mean(1),abs(y).mean(1)))
    counts = np.array([(chrom==k).sum() for k in keys])
    totals = np.array([errors[chrom==k].sum(0) for k in keys])
    output = []
    for draws in schedules:
        weights = np.vstack([np.ones(n),1.-np.eye(n),scorer._weights(n,draws)])
        avg = (weights@totals)/(weights@counts)[:,None]
        output.extend(_summaries(['zero'],avg[:,0],avg[:,1:],['zero'],[1],n,draws,'replicate'))
    return output


def gate(by_lab):
    if (set(by_lab)!=set(SITES) or any([v['draws'] for v in rows] not in
            ([16384],[16384,65536]) for rows in by_lab.values())):
        raise ValueError('Incomplete comparison')
    return all(v['gain']>0 and v['lower_97_5']>0 and min(v['omissions'])>0
               for rows in by_lab.values() for v in rows)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write('\n')
    return digest(path)


def check_files(base,entries):
    for k,pin in entries.items():
        if Path(k).is_absolute() or '..' in Path(k).parts or digest(base/k)!=pin:
            raise ValueError(f'File mismatch for {k}')


def verified(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Receipt changed at {path}')
    report = json.loads(path.read_bytes())
    check_files(path.parent,report['files'])
    return report


def complete(dest,receipts):
    if set(receipts)!={tag(t) for t in settings()}:
        raise ValueError('Need all eight prediction sets')
    for key,pin in receipts.items():
        report = verified(dest/key/'issued.json',pin)
        if key!=tag([report['site'],report['panel'],report['center']]):
            raise ValueError('Wrong prediction set')


def recover(folder,pin,packet,methods):
    report = verified(folder/'issued.json',pin)
    if (report['methods']!=methods or report['study']!=706 or report['plan']!=study.PLAN
            or report['groups']!=study.groups_for(methods) or report['site']!=str(packet['site'])
            or tag((report['site'],report['panel'],report['center']))!=folder.name
            or 'forecasts.npz' not in report['files']):
        raise ValueError('Forecast roster or setting changed')
    idx = np.flatnonzero(packet[report['panel']])
    with np.load(folder/'forecasts.npz') as f:
        np.testing.assert_array_equal(f['indices'],idx)
        np.testing.assert_array_equal(f['genes'],packet['genes'][idx])
        np.testing.assert_array_equal(f['chromosome'],packet['chromosome'][idx])
        np.testing.assert_array_equal(f['names'],methods)
        return f['predictions']


def decisions(reports):
    def passes(label,mode,contrast='field'):
        return gate({site:reports[tag((site,'common',mode))]['comparisons'][label][contrast]
                     for site in SITES})
    return dict(primary=passes('integrated','training'),external=passes('704.recruitment','platform'),
                earlier=passes('696.joint','training'),contributions={
                    k:passes('integrated','training',k) for k in ABLATIONS})


def runtime():
    return dict(python=platform.python_version(),machine=platform.machine(),
                numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                xgboost=xgboost.__version__)


def seal(dest):
    root = dest.parent
    files = {f:digest(REPO/f) for f in FILES}
    if files[FILES[0]]!=PLAN or digest(dest/'plan.md')!=PLAN:
        raise ValueError('Unexpected test protocol')
    prior = study.load_priors(root)
    names = ordered_names(list(prior['external']))
    archives = {}
    for module in MODULES:
        folder = root/('2026-12-18-systems-'+module)/'issued'
        files_here = ['issued.json']
        if module in study.INPUTS:
            files_here.append(study.INPUTS[module][1])
        elif module=='atlas':
            files_here += ['metadata.npz','transcription.npz','pathways.npz','gpr.npz']
        for k in files_here:
            path = folder/k
            archives[str(path.relative_to(root))] = digest(path)
    rehearsal = root/MODEL/'rehearsal'/'issued.json'
    trial = verified(rehearsal,digest(rehearsal))
    if (trial['methods']!=names or trial['site']!='Synthetic' or trial['plan']!=study.PLAN
            or trial['groups']!=study.groups_for(names) or trial['genes']!=16150):
        raise ValueError('Synthetic rehearsal incomplete')
    for f in ('rehearsal/issued.json','rehearsal/forecasts.npz','frozen.sha256','plan.md'):
        archives[MODEL+'/'+f] = digest(root/MODEL/f)
    for k in (root/MODEL/'code').rglob('*.py'):
        name = str(k.relative_to(root/MODEL/'code'))
        if digest(k)!=digest(REPO/name):
            raise ValueError('Rehearsed code changed')
        files[name] = digest(k)
    lock = dict(study=711,files=files,archives=archives,protocol=PLAN,sites=list(SITES),
                methods=names,runtime=runtime(),settings=settings())
    print('Locked',write(dest/'lock.json',lock),flush=True)


def check_lock(dest,pin):
    if digest(dest/'lock.json')!=pin:
        raise ValueError('Invalid assessment lock')
    lock = json.loads((dest/'lock.json').read_bytes())
    if (lock['study']!=711 or lock['sites']!=list(SITES) or lock['runtime']!=runtime()
            or lock['protocol']!=PLAN or not set(FILES)<=set(lock['files'])
            or lock['settings']!=list(map(list,settings()))):
        raise ValueError('Wrong prediction design')
    check_files(REPO,lock['files'])
    check_files(dest.parent,lock['archives'])
    return lock


def private_packet(root,site,lock_pin,data_pin):
    from scripts.systems_polysomes_acquire import load_packet
    path = root/DATA/'issued.json'
    if digest(path)!=data_pin or json.loads(path.read_bytes())['lock']!=lock_pin:
        raise ValueError('Acquisition provenance changed')
    return load_packet(root/DATA,site,data_pin)


def predict(dest,lock_pin,data_pin):
    lock = check_lock(dest,lock_pin)
    x = study.load_priors(dest.parent)
    if ordered_names(list(x['external']))!=lock['methods']:
        raise ValueError('Different control names')
    bank = dest/'forecasts'
    bank.mkdir(exist_ok=True)
    receipts = {}
    for setting in settings():
        normal_pressure()
        site,panel,center = setting
        key = tag(setting)
        packet = private_packet(dest.parent,site,lock_pin,data_pin)
        model.validate(packet,x,site)
        path = bank/key
        if not path.exists():
            model.issue(packet,x,panel,center,path)
            write(path/'source.json',dict(lock=lock_pin,source=data_pin,issued=digest(path/'issued.json')))
        src = json.loads((path/'source.json').read_bytes())
        if src!=dict(lock=lock_pin,source=data_pin,issued=digest(path/'issued.json')):
            raise ValueError('Unverified previous run')
        recover(path,src['issued'],packet,lock['methods'])
        receipts[key] = src['issued']
        del packet
    complete(bank,receipts)
    check_lock(dest,lock_pin)
    print('Frozen',write(bank/'frozen.json',dict(lock=lock_pin,data=data_pin,receipts=receipts)),flush=True)


def selected(folder,report):
    contrasts = {model:{} for model in FOCAL}
    wanted = {'field','pairs','singles','own_pairs','688.zero',*ABLATIONS,*FOCAL}
    with gzip.open(folder/'comparisons.jsonl.gz','rt') as f:
        for line in f:
            entry = json.loads(line)
            if entry['comparison'] in wanted:
                contrasts[entry['model']].setdefault(entry['comparison'],[]).append(entry)
    for model,expected in zip(FOCAL,(31465,19437,15555),strict=True):
        if (any(r['rivals']!=expected for r in contrasts[model]['field']) or
                [r['draws'] for r in contrasts[model]['field']]!=report['schedules']):
            raise ValueError('Invalid field or incomplete schedule')
    return contrasts


def evaluate(dest,lock_pin,data_pin,frozen_pin):
    lock = check_lock(dest,lock_pin)
    bank = dest/'forecasts'
    path = bank/'frozen.json'
    if digest(path)!=frozen_pin:
        raise ValueError('Invalid prediction lock')
    release = json.loads(path.read_bytes())
    if release['data']!=data_pin or release['lock']!=lock_pin:
        raise ValueError('Unmatched acquisition')
    complete(bank,release['receipts'])
    output = dest/'assessment'
    output.mkdir(exist_ok=True)
    reports = {}
    for setting in settings():
        normal_pressure()
        site,panel,center = setting
        key = tag(setting)
        packet = private_packet(dest.parent,site,lock_pin,data_pin)
        names = lock['methods']
        predictions = recover(bank/key,release['receipts'][key],packet,names)
        actual,held = truth(packet,panel,center)
        chrom = packet['chromosome'][packet[panel]]
        folder = output/key
        if not folder.exists():
            scorer.score(folder,predictions,actual,chrom,names,study.groups_for(names))
            write(folder/'source.json',dict(frozen=frozen_pin,issued=digest(folder/'summary.json')))
        src = json.loads((folder/'source.json').read_bytes())
        if src['frozen']!=frozen_pin:
            raise ValueError('Incompatible assessment')
        report = verified(folder/'summary.json',src['issued'])
        if report['expanded']!=31901:
            raise ValueError('Unexpected number of estimates')
        reference_rows = reference(actual,held,chrom,report['schedules'])
        comparisons = selected(folder,report)
        reports[key] = dict(pin=src['issued'],genes=report['genes'],draws=report['schedules'],
                            reference=reference_rows,comparisons=comparisons)
        print('Saved assessment',key,src['issued'],flush=True)
        del packet,predictions
    print('Evaluated',write(output/'decisions.json',dict(lock=lock_pin,data=data_pin,frozen=frozen_pin,
                            passes=decisions(reports),panels=reports)),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('step',choices=['seal','predict','evaluate'])
    parser.add_argument('pins',nargs='*')
    args = parser.parse_args()
    {'seal':seal,'predict':predict,'evaluate':evaluate}[args.step](args.folder,*args.pins)
