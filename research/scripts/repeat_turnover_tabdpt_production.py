"""Issue original F104 TabDPT forwards against frozen source tensors and direct CPU controls."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from repeat_turnover_gpu_original import FAMILY,digest
from repeat_turnover_gpu_tabdpt import WEIGHTS,raw_check
from repeat_turnover_sparse_source import save_json,save_npz


def issue(root,case,device):
    import torch
    from tabdpt.model import TabDPTModel
    from tabdpt.regressor import TabDPTRegressor
    from repeat_turnover_transfer37_tabdpt_original import tensor_hash
    import repeat_turnover_sparse_predict as science
    area=root/'gpu_tabdpt';stage=root/'analyses'/FAMILY/'originals';out=area/'production'/case/device
    out.mkdir(parents=True,exist_ok=True)
    packet=stage/(case+'_packet.npz');metadata=json.loads(packet.with_suffix('.json').read_text())
    registry=area/'native_inputs/source.json';controls=area/'normalized_verified.json';entry=json.loads(registry.read_text())['cases'][case]
    compact=area/'native_inputs'/(case+'.npz');weights=Path('/workspace/vcell_shared/weights/tabdpt1_3.safetensors')
    if device not in ('cpu','gpu','cpu_full') or (entry['packet']!=digest(packet) or digest(compact)!=entry['compact'] or
        digest(weights)!=WEIGHTS or not all(v['accepted'] for v in json.loads(controls.read_text()).values()) or
        metadata['held_protein_outcomes'] or digest(Path(science.__file__))!=digest(root/'analyses'/FAMILY/'repro/repeat_turnover_sparse_predict.py')):
        raise ValueError('Different scientific controls, weights, wrapper or receiving matrix')
    with np.load(packet) as b:x,y,q,ids,train=(b[n] for n in ('x','y','q','ids','train_ids'))
    with np.load(compact) as b:source={k:torch.from_numpy(b[k]) for k in b.files}
    cpu=out.parent/'cpu';reference=json.loads((cpu/'references.json').read_text()) if device!='cpu' else None
    if reference and reference['native_inputs']!=digest(registry):raise ValueError('Different CPU qualification')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    device_model=None;pre=TabDPTRegressor._preprocess;forward=TabDPTModel.forward;seed=0;j=0;rows=(len(q)+255)//256
    traces=[];checks=[];max_local_difference=0.
    def prepared(model,*args,**kwargs):
        nonlocal seed,max_local_difference
        native=pre(model,*args,**kwargs);permutation=source['permutations'][seed];seed+=1
        torch.testing.assert_close(permutation,native.feat_perm,rtol=0,atol=0)
        cols=permutation.numel();pad=model.max_features-cols
        xx=torch.nn.functional.pad(source['x'][:,permutation],(0,pad)).unsqueeze(0)
        qq=torch.nn.functional.pad(source['q'][:,permutation],(0,pad)).unsqueeze(0)
        for original,saved in ((native.X_ctx,xx),(native.X_query,qq),(native.y_ctx,source['y']),
                               (native.mean_y,source['mean']),(native.std_y,source['sd'])):
            torch.testing.assert_close(original,saved,rtol=0,atol=2e-6)
            max_local_difference=max(max_local_difference,float((original-saved).abs().max()))
        if device=='cpu':model.X_test=model.X_test[:256]
        return replace(native,X_ctx=xx,X_query=qq,y_ctx=source['y'],mean_y=source['mean'],std_y=source['sd'])
    def measured(model,*,x_src,y_src,is_cls):
        nonlocal j,device_model
        index=j*rows if device=='cpu' else j;j+=1
        evidence=entry['calls'][index]
        if is_cls or tensor_hash(x_src)!=evidence['x'] or tensor_hash(y_src)!=evidence['y']:
            raise ValueError(f'Native CPU witness differs for {case} call {index}')
        if device=='gpu' and device_model is None:device_model=copy.deepcopy(model).cuda().eval()
        xx=x_src.cuda() if device=='gpu' else x_src;yy=y_src.cuda() if device=='gpu' else y_src
        active=device_model if device=='gpu' else model
        output=forward(active,x_src=xx,y_src=yy,is_cls=False).cpu();raw=output.detach().numpy()
        if raw.shape!=(evidence['rows'],1,2064) or not np.isfinite(raw).all():raise ValueError('Incomplete native regression head')
        if index%rows==0 or device=='gpu':
            duplicate=forward(active,x_src=xx,y_src=yy,is_cls=False).cpu()
            torch.testing.assert_close(output,duplicate,rtol=0,atol=0)
        raw_path=out/f'{index:03d}.npz'
        if device!='cpu' and index%rows==0:
            ref=cpu/raw_path.name
            if digest(ref)!=reference['raw'][str(index)]:raise ValueError('Different registered native CPU reference')
            with np.load(ref) as b:
                checks.append(raw_check(b['raw'],raw))
                if device=='cpu_full':np.testing.assert_equal(b['raw'],raw)
        if device=='cpu':save_npz(raw_path,dict(raw=raw))
        else:save_npz(raw_path,dict(raw=raw,x_src=x_src.numpy(),y_src=y_src.numpy()))
        row=dict(x=evidence['x'],y=evidence['y'],output=digest(raw_path),index=index,rows=len(raw),packet=metadata['packet'])
        save_json(raw_path.with_suffix('.json'),row);traces.append(row)
        return output
    with patch.object(TabDPTRegressor,'_preprocess',prepared),patch.object(TabDPTModel,'forward',measured):
        fields=science.public(x,y,q,'tabdpt',weights)
    names=sorted(fields);pred=np.column_stack([fields[n] for n in names]);prefix=len(pred)
    if names!=['mean','median'] or seed!=8 or j!=(8 if device=='cpu' else len(entry['calls'])) or prefix!=(min(256,len(q)) if device=='cpu' else len(q)):
        raise ValueError('Incomplete source or output coverage')
    bank=out/(case+'_tabdpt.npz');save_npz(bank,dict(names=np.array(['tabdpt/'+n for n in names]),values=pred,ids=ids[:prefix],train_ids=train))
    if device=='cpu':
        save_json(out/'references.json',dict(native_inputs=digest(registry),bank=digest(bank),raw={str(r['index']):r['output'] for r in traces},
                  local_normalization_maximum=max_local_difference,rows=prefix))
        return
    cpu_bank=cpu/bank.name
    if digest(cpu_bank)!=reference['bank'] or len(checks)!=8:raise ValueError('Incomplete 8-seed CPU comparison')
    with np.load(cpu_bank) as b:delta=np.abs(b['values'].astype(float)-pred[:len(b['ids'])]);smax=delta.max(0);smean=delta.mean(0)
    if max(smax)>1e-5 or max(smean)>2e-6:raise ValueError('Different native-unit held-masked output')
    save_json(bank.with_suffix('.json'),dict(output=digest(bank),packet=metadata['packet'],source=metadata['registration'],
              wrapper=digest(Path(science.__file__)),rows=len(ids),sources=dict(weights=WEIGHTS),raw_forwards=traces,
              queries=[],held_outcomes_read=0,qualification=dict(original_control=digest(controls),native_inputs=digest(registry),
              cpu_reference=digest(cpu/'references.json'),raw_cpu=checks,maximum=smax.tolist(),mean=smean.tolist(),
              local_normalization_maximum=max_local_difference,device=device,verbatim_forward_repeats=(len(traces) if device=='gpu' else 8))))


if __name__=='__main__':issue(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
