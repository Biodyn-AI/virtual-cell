"""Study 719. Learn and issue RNA filters without access to a destination response."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.systems_polymerase_controls import folds
from scripts.systems_promoters_issue import CLOCKS, REPO, digest, guard, inventory, resources
from scripts.systems_setpoint_issue import network
from vhcell.systems_rna_filter import MODES, TIMES, centered, design, expand, fit, sample

PLAN = 'cb0d2e59061f5f440b14dc6312de2fdc8ba17c74e01826dd2b0206d21c77b589'
SOURCE = {'wide':('harvests-wide','c8aef4ded3992fa7aadbc75e151fa9bc030205db67333cf9684020f6a2f75d0e'),
          'strict':('harvests','6b5b657632fd6ae2cd218fa7d8d51cb70706a9d2bdf9a28b67d9950f96d334bf')}
SETPOINT = '97d8e6da63df8ed5ccf4c6e57ae11f952ae6448bb6a228a016f88c27b458d71f'
REFERENCE = '1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b'
STABILITY = '4381cbf1a76a4ee1362edfd187101db7da97ae560b594def99ab42b1c445247e'
CODE = ('src/vhcell/systems_rna_filter.py','scripts/systems_rna_filter_issue.py',
        'tests/test_systems_rna_filter.py','tests/test_systems_rna_filter_issue.py',
        'scripts/systems_promoters_issue.py','scripts/systems_polymerase_controls.py',
        'scripts/systems_setpoint_issue.py','scripts/systems_proteostasis_issue.py')
LABELS = (*MODES,'linear','free','equal','direct')


def study(root,tag):
    return root/('2026-12-18-systems-'+tag)


def check_packet(fields,genes,chromosome):
    np.testing.assert_array_equal(fields['genes'],genes)
    np.testing.assert_array_equal(fields['chromosome'],chromosome)
    np.testing.assert_array_equal(fields['minutes'],np.r_[0,TIMES])
    np.testing.assert_array_equal(fields['channels'],['exon','intron','proximal','distal'])


def source_paths(root):
    paths = []
    for study_tag,names in [('atlas',['metadata','transcription','pathways','gpr']),
                            ('architecture',['architecture']),('setpoint',['forecasts']),
                            *((tag,['harvests']) for tag,_ in SOURCE.values())]:
        folder = study(root,study_tag)/'issued'
        paths += [folder/'issued.json',*(folder/(name+'.npz') for name in names)]
    return [*paths,study(root,'stability')/'issued_v2/stability.npz']


def biology(root):
    atlas = study(root,'atlas')
    with np.load(atlas/'issued/metadata.npz') as data:
        genes,chromosome = data['genes'],data['chromosome']
    graph = tuple(block.astype(float) for block in network(atlas,genes))
    clock = np.array(CLOCKS)
    files = inventory(study(root,'setpoint')/'issued',SETPOINT,['forecasts.npz'])
    with np.load(files['forecasts.npz']) as prior:
        np.testing.assert_array_equal(prior['genes'],genes)
        np.testing.assert_array_equal(prior['minutes'],clock)
        ids = [list(prior['names']).index(k) for k in ('setpoint','no_durable','no_transient')]
        curves = prior['rna'][ids]
    nuclear = curves[:,np.searchsorted(clock,TIMES)].transpose(2,1,0)
    path = study(root,'stability')/'issued_v2/stability.npz'
    if digest(path)!=STABILITY:
        raise ValueError('Wrong stability estimates')
    with np.load(path) as decay:
        np.testing.assert_array_equal(decay['genes'],genes)
        half = decay['rna_half_min']
    measured_half = np.isfinite(half)
    half = np.where(measured_half,half,240.)
    files = inventory(study(root,'architecture')/'issued',REFERENCE,['architecture.npz'])
    with np.load(files['architecture.npz']) as ref:
        np.testing.assert_array_equal(ref['genes'],genes)
        raw = np.column_stack([np.log1p(ref[k]) for k in
            ('genomic_span_nt','mrna_nt','utr5_nt','utr3_nt','exon_n')]+[ref['gc']])
        z = (raw-np.nanmedian(raw,axis=0))/np.nanstd(raw,axis=0)
        features = np.column_stack([np.nan_to_num(z).clip(-3.,3.),ref['valid'],
                                    measured_half])
    if len(genes)!=19301 or not np.isfinite(nuclear).all() or (half<=0).any():
        raise ValueError('Unexpected reference inputs')
    return genes,chromosome,(nuclear,features,half,graph),curves[0]


def crossfit(inputs,y,groups,seed,controls):
    if not np.array_equal(np.unique(groups),np.arange(4)):
        raise ValueError('A chromosome group is missing')
    output = {}
    truth = np.full_like(y,np.nan)
    for k in range(4):
        hold = groups==k
        labels = y.copy()
        labels[hold] = np.nan
        issued = fit(inputs,labels,hold,seed+k,controls=controls)
        truth[hold] = y[hold]-np.nanmedian(labels,axis=0)
        for key,z in issued.items():
            output.setdefault(key,np.full_like(y,np.nan))[hold] = z
    if not all(np.isfinite(x).all() for x in output.values()):
        raise ValueError('Incomplete prediction coverage')
    return output,truth


def diagnostics(y,predictions):
    present = np.isfinite(y)
    report = dict(observations=int(present.sum()),mae={},clock_mae={})
    for key,p in predictions.items():
        if p.shape!=y.shape or not np.isfinite(p[present]).all():
            raise ValueError('Missing source predictions')
        gap = abs(p-y)
        report['mae'][key] = float(gap[present].mean())
        report['clock_mae'][key] = np.nanmean(gap,axis=(0,1)).tolist()
    return report

def run_map(root,key,genes,chromosome,bio):
    tag,pin = SOURCE[key]
    files = inventory(study(root,tag)/'issued',pin,['harvests.npz'])
    groups = folds(chromosome)
    shape = (3,len(genes),6)
    forecasts = {k:np.full(shape,np.nan) for k in LABELS}
    truth = np.full(shape,np.nan)
    with np.load(files['harvests.npz']) as packet:
        check_packet(packet,genes,chromosome)
        for split in range(3):
            resources()
            x,y = sample(packet,split)
            forecasts['direct'][split] = np.nan_to_num(centered(x['log2fc'][0]))
            for name in MODES:
                resources()
                inputs = design(x,*bio,name)
                pred,responses = crossfit(inputs,y,groups,71900+10*split,name=='filter')
                forecasts[name][split] = pred.pop('filter')
                if name=='filter':
                    truth[split] = responses
                    for control in ('linear','equal','free'):
                        forecasts[control][split] = pred.pop(control)
                if pred:
                    raise ValueError('Unregistered fitted method')
                del inputs
                print('Issued',key,split,name,flush=True)
    stats = diagnostics(truth,dict(forecasts,zero=np.zeros(shape)))
    return forecasts,stats


def issue(dest):
    root,folder = dest.parent,dest/'issued'
    clock = np.array(CLOCKS)
    paths = source_paths(root)
    outputs = [folder/k for k in ('forecasts.npz','folds.npz','issued.json')]
    track = [REPO/k for k in CODE]
    sys.addaudithook(guard([*paths,*outputs,*track,dest/'plan.md']))
    if digest(dest/'plan.md')!=PLAN:
        raise ValueError('Wrong registered plan')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    resources()
    folder.mkdir()
    report = dict(study=719,plan=PLAN,nominee='wide_filter',sources=SOURCE,torch=torch.__version__,
                  code={k:digest(REPO/k) for k in CODE},inputs={str(p.relative_to(root)):digest(p)
                  for p in paths},diagnostics={})
    genes,chromosome,bio,reference = biology(root)
    if bio[1].shape!=(len(genes),8):
        raise ValueError('Biological feature dimensions')
    curves,held = {},{}
    for key in SOURCE:
        forecasts,stats = run_map(root,key,genes,chromosome,bio)
        report['diagnostics'][key] = stats
        for label,replicates in forecasts.items():
            name = key+'_'+label
            held[name] = replicates
            curves[name] = expand(replicates.mean(0),clock)
        curves[key+'_continue'] = expand(forecasts['filter'].mean(0),clock,reference)
    rna = np.stack(list(curves.values()))
    if rna.shape!=(24,16,19301) or not np.isfinite(rna).all() or rna[:,0].any():
        raise ValueError('Invalid forecast shape, support or baseline')
    with outputs[0].open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=clock,names=list(curves),rna=rna)
    with outputs[1].open('xb') as f:
        np.savez_compressed(f,genes=genes,chromosome=chromosome,minutes=TIMES,**held)
    with np.load(outputs[0]) as check:
        np.testing.assert_array_equal(check['rna'],rna)
    with np.load(outputs[1]) as check:
        for name,value in held.items():
            np.testing.assert_array_equal(check[name],value)
    report.update(names=list(curves),files={p.name:digest(p) for p in outputs[:2]})
    with outputs[2].open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print('Complete',digest(outputs[2]),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
