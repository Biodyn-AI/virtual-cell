"""Reproduce the native training-target normalization for every intact F104 packet."""
import ast
import json
from pathlib import Path
import sys

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def collect(folder, original):
    import torch
    from repeat_turnover_transfer37_tabdpt_original import tensor_hash

    utils = original/'utils.py'
    if digest(utils) != '2d576b6e1d6c95ab4926459e6cc91b4d5528aa0a850cd00269c2b93d1c3954cb':
        raise ValueError('Different source of the original normalization')
    # Execute only the four unmodified published functions; the other functions
    # import optional FAISS machinery used for smaller training neighborhoods.
    module = ast.parse(utils.read_text())
    names = {'convert_to_torch_tensor','maskmean','maskstd','normalize_data'}
    module.body = [n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in module.body} != names: raise ValueError('Missing original functions')
    env = dict(torch=torch,np=np)
    exec(compile(module,str(utils),'exec'),env)
    torch.set_num_threads(2)
    stage = folder/'originals'
    records = json.loads((stage/'source_packets.json').read_text())['cases']
    out = folder/'runpod_gpu_tabdpt/normalized'
    out.mkdir(exist_ok=True)
    cases = {}
    for case, sha in sorted(records.items()):
        packet = stage/(case+'_packet.npz')
        metadata = json.loads(packet.with_suffix('.json').read_text())
        if digest(packet)!=sha or metadata['packet']!=sha or metadata['held_protein_outcomes']:
            raise ValueError('Different registered packet')
        with np.load(packet) as b:
            y=b['y']
        if y.ndim!=1 or len(y)>1536 or not np.isfinite(y).all():raise ValueError('Not a full stacked training context')
        target=env['convert_to_torch_tensor'](y).float()
        normalized,mean,sd=env['normalize_data'](target,return_mean_std=True)
        context=normalized[None,:].float()
        h=tensor_hash(context)
        native=stage/'public'/(case+'_tabdpt.json')
        genuine=None
        if native.exists():
            saved=json.loads(native.read_text())
            if saved['packet']!=sha or {r['y'] for r in saved['raw_forwards']}!={h}:
                raise ValueError(f'Training normalization mismatch in {case}')
            genuine=dict(sidecar=digest(native),forwards=len(saved['raw_forwards']))
        file=out/(case+'.npz')
        save_npz(file,dict(y=context.numpy(),mean=mean.numpy(),sd=sd.numpy()))
        cases[case]=dict(packet=sha,normalized_source=h,output=digest(file),original=genuine)
    required=('cambridge_covered_direct','nagoya_covered_direct')
    if not all(cases[k]['original'] for k in required):raise ValueError('Missing independent native witnesses')
    save_json(out/'source.json',dict(cases=cases,normalizer=digest(utils),implementation=digest(Path(__file__)),
              torch=torch.__version__,held_protein_values_read=0))


if __name__=='__main__':collect(Path(sys.argv[1]),Path(sys.argv[2]))
