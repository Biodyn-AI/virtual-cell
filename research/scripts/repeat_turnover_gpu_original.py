"""Apply the F116 CPU-draw/network-only CUDA recipe to frozen protein design matrices."""
import ast
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

FAMILY='2026-12-08-repeat-arrested-rate-turnover'
ADAPTER='38a6765d2310b8b91d22ae3b50f6c540c7571ed259e0497419c58bd3c391d794'


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def prefix_bank(bank,rows):
    if not 0<rows<=len(bank['ids']):raise ValueError('Invalid native reference row count')
    clipped={key:bank[key][:rows] for key in ('ids','values','quantiles')}
    return dict(clipped,train_ids=bank['train_ids'],names=bank['names'])


def issue(root,case,engine,device,rows,attempt):
    from unittest.mock import patch
    import repeat_kumo_regression as sdk
    import repeat_turnover_sparse_predict as science
    import torch

    stage=root/'analyses'/FAMILY/'originals'
    packet=stage/(case+'_packet.npz');meta=json.loads(packet.with_suffix('.json').read_text())
    registry=json.loads((stage/'source_packets.json').read_text())
    repro=stage.parent/'repro'
    if (digest(packet)!=meta['packet'] or registry['cases'][case]!=meta['packet'] or meta['held_protein_outcomes'] or
        engine not in meta['engines'] or digest(Path(science.__file__))!=digest(repro/'repeat_turnover_sparse_predict.py') or
        digest(Path(sdk.__file__))!=digest(repro/'repeat_kumo_regression.py')):
        raise ValueError('Different frozen source, roster or published wrapper')
    with np.load(packet) as bank:
        x,y,q,ids,train=(bank[key] for key in ('x','y','q','ids','train_ids'))
    if rows:
        if rows!=256 or len(q)<rows:raise ValueError('Expected first complete native query batch')
        q,ids=q[:rows],ids[:rows]
    predict=science.public
    if device=='gpu':
        # Reuse the exact F116 recipe also qualified for F68. Import its numerical
        # function alone because the original file also launches its own study.
        source=Path('/workspace/f116/split_kumo.py')
        if digest(source)!=ADAPTER:raise ValueError('CUDA numerical adapter changed')
        tree=ast.parse(source.read_bytes())
        tree.body=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom)) or
                   isinstance(node,ast.FunctionDef) and node.name=='cpu_recipe_cuda_network']
        namespace={};exec(compile(tree,str(source),'exec'),namespace)
        predict=namespace['cpu_recipe_cuda_network']
        torch.cuda.set_per_process_memory_fraction(.84)
    elif device not in ('cpu','cpu_spilled'):raise ValueError('Unknown prediction device')
    torch.set_num_threads(1)
    cube=[];native=sdk.summarize_quantiles
    def capture(raw):
        summary=native(raw);cube.append(raw.copy());return summary
    spill=nullcontext([])
    if device=='cpu_spilled':
        from repeat_turnover_cpu_spill import spilled_cpu_contexts
        spill=spilled_cpu_contexts(root/'gpu/spill')
    with spill as cached_sizes,patch.object(sdk,'summarize_quantiles',capture):
        estimates=predict(x,y,q,engine,root/'cache/hub')
    names=sorted(estimates);values=np.column_stack([estimates[n] for n in names])
    quantiles=np.concatenate(cube)
    if quantiles.shape!=(len(q),999) or not np.isfinite(quantiles).all() or len(q)!=len(ids):raise ValueError('Invalid native grid')
    output=root/'gpu'/attempt/(case+'_'+engine+'.npz');output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,names=np.array([engine+'/'+n for n in names]),values=values,ids=ids,train_ids=train,quantiles=quantiles)
    side=dict(output=digest(output),packet=meta['packet'],source=meta['registration'],
              wrapper=digest(Path(science.__file__)),rows=len(ids),sources={'weights':sdk.CHECKPOINTS[engine.split('_')[1]]},
              raw_forwards=[],queries=[len(c) for c in cube],held_outcomes_read=0,adapter=ADAPTER if device=='gpu' else None,
              device=device,weights_device='cuda' if device=='gpu' else 'cpu',ensemble_device='cpu',torch=torch.__version__,
              peak_gpu_bytes=torch.cuda.max_memory_reserved() if device=='gpu' else 0,cpu_cache_bytes=cached_sizes)
    output.with_suffix('.json').write_text(json.dumps(side,indent=2)+'\n')


if __name__=='__main__':issue(Path(sys.argv[1]),*sys.argv[2:5],int(sys.argv[5]),sys.argv[6])
