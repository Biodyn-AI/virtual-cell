"""On two previously released studies, restrict all methods to the 7-to-6 common panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_antigen import MarkerEstimator
from scripts.repeat_antigen_evaluate import compare
from scripts.repeat_sparse_distill import padded
from scripts.repeat_sparse_learning import SEEN, Sparse
from scripts.repeat_surface_baselines import local_models
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_score import loss_table


MODES = ('stable','spectrum')


def historical(sample):
    return {'x':sample['x'][:,SEEN], 'y':sample['y'][:,:6], 'query':sample['query'][:,SEEN]}


def arrays(sample,*,references=128):
    x,y,q = (sample[k] for k in ('x','y','query'))
    if (references not in (16,128) or x.shape!=(references,7) or y.shape!=(references,6) or q.ndim!=2 or q.shape[1]!=7
            or not len(q) or any(t.dtype.kind not in 'ui' or t.min()<0 for t in (x,y,q))):
        raise ValueError('Expected paired and query counts in the shared panel order')
    return torch.tensor(np.c_[x,y],dtype=torch.float32)[None],torch.tensor(q,dtype=torch.float32)[None]


def load(folder,*,benchmarks=True):
    models,hashes = {},{}
    for mode in MODES:
        for suffix in (('','_marker') if benchmarks else ('',)):
            key = mode+suffix
            path = folder/(key+'.pt')
            hashes[key] = sha256(path.read_bytes()).hexdigest()
            if path.with_suffix('.sha256').read_text().split()!=[hashes[key],path.name]:
                raise ValueError('Training checkpoint differs')
            state = torch.load(path,weights_only=True,map_location='cpu')
            if suffix:
                net = MarkerEstimator(CaptureEstimator('mixture'))
                net.load_state_dict(state)
                models[mode+'_masked'] = net.eval()
            else:
                for branch in ('direct','auxiliary'):
                    net = Sparse()
                    net.load_state_dict(state[branch])
                    models[mode+'_'+branch] = net.eval()
    return models,hashes


def library(field):
    output = field.copy()
    for name in ('direct','auxiliary'):
        output[name] = (field['stable_'+name]+field['spectrum_'+name])/2
    if 'stable_masked' in field:
        output['masked'] = (field['stable_masked']+field['spectrum_masked'])/2
    output['small_mean'] = (output['direct']+output['auxiliary'])/2
    return output


@torch.inference_mode()
def predict(models,sample,*,references=128):
    ref,q = arrays(sample,references=references)
    original = padded(ref,q)
    field = {}
    for key,net in models.items():
        field[key] = (net(*original)[0,:,:6] if key.endswith('_masked')
                      else net(ref,q,references=references)[0][0]).numpy()
    return library(field)


def summarize(scores):
    count = len(scores['masked'])
    draws = np.random.default_rng(310).multinomial(count,[1/count]*count,16384)/count
    report = dict(scores={k:v.tolist() for k,v in scores.items()},ablation={},previous={},local={})
    local = [k for k in scores if k=='marginal' or k.startswith('neighbors_')]
    for key,v in scores.items():
        if key in local:
            continue
        if key.endswith('auxiliary'):
            rival = key.replace('auxiliary','direct')
            report['ablation'][key] = compare(v,scores[rival][:,None],[rival],draws)
        if key!='masked':
            report['previous'][key] = compare(v,scores['masked'][:,None],['masked'],draws)
        if local:
            report['local'][key] = compare(v,np.stack([scores[k] for k in local],1),local,draws)
    return report


def records(history):
    """Check all calibration and outcome bytes against the signed historical manifest digests."""
    recovery = json.loads(Path('results/repeat_reserve_recovery.json').read_bytes())
    manifests = {}
    for stage in ('inputs','scored'):
        raw = (history/(stage+'.sha256')).read_bytes()
        if sha256(raw).hexdigest()!=recovery['stages'][stage]['release']:
            raise ValueError('Different historical release')
        for line in raw.decode().splitlines():
            sha,name = line.split('  ',1)
            manifests[name] = sha
    for site,n in [('Newcastle',54),('MGB',92)]:
        keys = sorted(k for k in manifests if k.startswith('calibration/'+site+'-'))
        if len(keys)!=n:
            raise ValueError('Wrong historical donor count')
        for k in keys:
            path = history/k
            out = 'outcomes/'+path.name
            if (sha256(path.read_bytes()).hexdigest()!=manifests[k]
                    or sha256((history/out).read_bytes()).hexdigest()!=manifests[out]):
                raise ValueError('Historical measurements changed')
            with np.load(path) as sample,np.load(history/out) as truth:
                np.testing.assert_array_equal(sample['ids'],truth['ids'])
                yield site,path.stem,historical(sample),truth['y'][:,:6]


def measure(folder,history):
    models,hashes = load(folder)
    studies = {}
    for site,key,sample,y in records(history):
        log = studies.setdefault(site,dict(donors=[],zero_input=[],scores={}))
        field = predict(models,sample)
        # Compare with the marginal and all nine distance-based local estimates.
        for name,cdf in local_models(**sample):
            field[name] = cdf
            if name=='neighbors_clr_40':
                break
        losses = loss_table(np.stack(list(field.values())),y)
        for name,loss in zip(field,losses):
            log['scores'].setdefault(name,[]).append(loss)
        log['zero_input'].append(int((sample['query'].sum(1)==0).sum()))
        log['donors'].append(key)
        print(site,len(log['donors']),flush=True)
    for log in studies.values():
        log.update(summarize({k:np.asarray(v) for k,v in log['scores'].items()}))
    return dict(seed=310,draws=16384,hashes=hashes,sites=studies)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('history',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    raw = json.dumps(measure(args.folder,args.history),allow_nan=False,indent=2)+'\n'
    if args.output.exists() and args.output.read_text()!=raw:
        raise ValueError('Different stored outcomes')
    if not args.output.exists():
        args.output.write_text(raw)
