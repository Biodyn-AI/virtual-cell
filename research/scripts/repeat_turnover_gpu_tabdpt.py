"""Check a CPU-preprocessed TabDPT forward on both genuine original protein controls."""
import copy
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from repeat_turnover_gpu_original import FAMILY,digest

WEIGHTS='97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb'


def raw_check(expected,actual):
    if expected.shape!=actual.shape or actual.ndim!=3 or actual.shape[1:]!=(1,2064):raise ValueError('Different native head or rows')
    delta=np.abs(expected.astype(float)-actual)
    maximum=float(delta.max());mean=float(delta.mean())
    if not np.isfinite(delta).all() or maximum>.001 or mean>.00005:raise ValueError(f'Native logit error {maximum}, {mean}')
    return dict(maximum=maximum,mean=mean,elements=delta.size)


def run(root,case,normalize=False):
    import torch
    import repeat_turnover_sparse_predict as science
    from tabdpt.model import TabDPTModel
    from tabdpt.regressor import TabDPTRegressor
    area=root/'gpu_tabdpt';stage=root/'analyses'/FAMILY/'originals';p=stage/(case+'_packet.npz');c=json.loads((area/'controls.json').read_text())[case]
    bank=area/case/'original.npz';weights=Path('/workspace/vcell_shared/weights/tabdpt1_3.safetensors')
    if c['packet']!=digest(p) or c['original']!=digest(bank) or c['wrapper']!=digest(Path(science.__file__)) or digest(weights)!=WEIGHTS:
        raise ValueError('Different original protein source, wrapper or pretrained weights')
    with np.load(p) as z:x,y,q,ids,train=(z[k] for k in ('x','y','q','ids','train_ids'))
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.set_per_process_memory_fraction(.84)
    forward=TabDPTModel.forward;device_model=None;checks=[];calls=0;chunks=(len(q)+255)//256
    def evaluate(model,*,x_src,y_src,is_cls):
        nonlocal device_model,calls
        if is_cls or x_src.device.type!='cpu' or y_src.device.type!='cpu':raise ValueError('Original CPU regressor preprocessing is required')
        if device_model is None:device_model=copy.deepcopy(model).to('cuda').eval()
        output=forward(device_model,x_src=x_src.cuda(),y_src=y_src.cuda(),is_cls=False).cpu()
        if calls%chunks==0:
            index=calls;file=area/case/f'{index:03d}.npz';m=c['native'][case+'/'+file.name]
            if digest(file)!=m['output']:raise ValueError('Different genuine complete source tensor')
            with np.load(file) as b:ox,oy,logits=(b[k] for k in ('x_src','y_src','raw'))
            px=x_src.detach().numpy();py=y_src.detach().numpy();dx=np.abs(ox.astype(float)-px);dy=np.abs(oy.astype(float)-py)
            with torch.inference_mode():paired=forward(device_model,x_src=torch.from_numpy(ox).cuda(),y_src=torch.from_numpy(oy).cuda(),is_cls=False).cpu().numpy()
            row=dict(index=index,x_equal=bool(np.array_equal(ox,px)),y_equal=bool(np.array_equal(oy,py)),x_max=float(dx.max()),y_max=float(dy.max()))
            for name,array in [('independent',output.detach().numpy()),('paired',paired)]:
                try:row[name]=raw_check(logits,array)
                except ValueError as exc:row[name]=dict(error=str(exc))
            checks.append(row)
        calls+=1;return output
    normalization=None
    with ExitStack() as stack:
        if normalize:
            normalization=json.loads((area/'normalized/source.json').read_text())['cases'][case]
            source=area/'normalized'/(case+'.npz')
            if normalization['packet']!=c['packet'] or digest(source)!=normalization['output']:
                raise ValueError('Different native training-target transformation')
            with np.load(source) as s:fields={k:torch.from_numpy(s[k]) for k in ('y','mean','sd')}
            original_preprocess=TabDPTRegressor._preprocess
            def same_target_context(model,*args,**kwargs):
                prepared=original_preprocess(model,*args,**kwargs)
                # Both source stacks cover all training rows. Only the small
                # platform difference in the two published reductions is allowed.
                for actual,saved in ((prepared.y_ctx,fields['y']),(prepared.mean_y,fields['mean']),
                                     (prepared.std_y,fields['sd'])):
                    torch.testing.assert_close(actual,saved,rtol=0,atol=2e-6)
                return replace(prepared,y_ctx=fields['y'],mean_y=fields['mean'],std_y=fields['sd'])
            stack.enter_context(patch.object(TabDPTRegressor,'_preprocess',same_target_context))
        stack.enter_context(patch.object(TabDPTModel,'forward',evaluate))
        values=science.public(x,y,q,'tabdpt',weights)
    names=sorted(values);estimates=np.column_stack([values[k] for k in names])
    if calls!=8*chunks or len(checks)!=8 or estimates.shape!=(len(q),2):raise ValueError('Incomplete eight-member original comparison')
    with np.load(bank) as b:
        np.testing.assert_array_equal(b['ids'],ids);np.testing.assert_array_equal(b['train_ids'],train)
        np.testing.assert_array_equal(b['names'],['tabdpt/'+k for k in names]);delta=np.abs(b['values'].astype(float)-estimates)
    maxes=delta.max(axis=0).tolist();means=delta.mean(axis=0).tolist()
    accepted=all(v['x_equal'] and v['y_equal'] and 'error' not in v['independent'] and 'error' not in v['paired'] for v in checks)
    accepted=accepted and max(maxes)<=1e-5 and max(means)<=2e-6
    suffix='_normalized_witness' if normalize else '_source_witness'
    out=area/(case+suffix+'.npz');np.savez_compressed(out,ids=ids,train_ids=train,names=np.array(names),values=estimates)
    out.with_suffix('.json').write_text(json.dumps(dict(packet=c['packet'],original=c['original'],output=digest(out),weights=WEIGHTS,
        rows=len(q),calls=calls,first_batch_seeds=checks,mean=means,maximum=maxes,accepted=accepted,
        native_normalization=normalization,held_values_read=0,peak_gpu_bytes=torch.cuda.max_memory_reserved()),indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],len(sys.argv)>3 and sys.argv[3]=='normalized')
