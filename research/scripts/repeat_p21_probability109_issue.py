"""Issue the conventional distributions on a one-core remote worker using pre-issue data."""
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
import time
from subprocess import CalledProcessError

import numpy as np
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_p21_paired_radiation_model import p53_future,unit
from repeat_p53_feedback import features,scales
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

SOURCE=('harvard_wt','darmstadt_wt_24')


def stream_packet(**arrays):
    out=io.BytesIO();np.savez_compressed(out,**arrays)
    return out.getvalue()


def checked(path,expected):
    if digest(path)!=expected:raise ValueError(f'Physical archive differs: {path}')
    return path


def native_deciles(bank,ids,terminal):
    from repeat_p21_probability109 import LEVELS
    with np.load(bank) as b:
        np.testing.assert_equal(b['ids'],ids)
        index=[np.flatnonzero(abs(b['quantiles']-level)<1e-7).item() for level in LEVELS]
        return b[terminal][:,index].astype(float)


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109'
    prior=root/'p21_paired_5gy';current=root/'p21_probability_new_sources'
    plan=repo/'docs/repeat_p21_probability109_plan.md';public=json.loads((stage/'public_inputs.json').read_text())
    checked(plan,public['registration'])
    held=json.loads((prior/'held_results.json').read_text())
    issue=json.loads(checked(prior/'issue_manifest.json',held['issue']).read_text())['files']
    worker=repo/'scripts/repeat_p21_probability109.py';adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    implementation=worker.read_text().replace('from repeat_p53_feedback import features,scales',inspect.getsource(scales)+'\n'+inspect.getsource(features))
    implementation=implementation.replace('from repeat_p21_paired_radiation_model import p53_future',inspect.getsource(p53_future))
    batches={};trace={};templates=[]
    for group in SOURCE+GROUPS:
        if group in SOURCE:
            p=checked(prior/(group+'_early.npz'),issue[group+'_early.npz'])
            truth=checked(prior/(group+'_outcomes.npz'),held['groups'][group]['outcome'])
            with np.load(p) as b,np.load(truth) as t:
                np.testing.assert_equal(b['ids'],t['ids'])
                z=b['early'];ids=b['ids'];y=np.where(t['observed'],(t['target']-z[:,-1])/scales(z),np.nan)
                templates.append(np.median(unit(b['upstream']),axis=0))
            trace[str(truth)]=digest(truth)
        else:
            p=checked(current/(group+'_early.npz'),public['groups'][group]['source'])
            with np.load(p) as b:z=b['early'];ids=b['ids'];y=np.full(len(ids),np.nan)
        trace[str(p)]=digest(p)
        if z.shape!=(len(y),16) or not np.isfinite(z).all():raise ValueError('Different receiving roster or clock')
        batches[group]=(ids,z,y)
    templates=np.stack(templates);source={}
    def call(name,mode,**values):
        out=stage/'conventional'/(name+'.npz');out.parent.mkdir(exist_ok=True)
        side=out.with_suffix('.json')
        payload=stream_packet(**values);inp=hashlib.sha256(payload).hexdigest()
        fields=dict(input=inp,implementation=hashlib.sha256(implementation.encode()).hexdigest(),
                    plan=digest(plan),mode=mode,receiving_endpoints=0)
        if not side.is_file():
            for retry in range(4):
                try:
                    raw=remote(adapter,implementation,mode,payload);break
                except CalledProcessError:
                    if retry==3:raise
                    time.sleep(20*(retry+1))
            with np.load(io.BytesIO(raw)) as b:
                np.testing.assert_equal(b['ids'],values['ids'])
                arrays={k:b[k] for k in b.files}
                if not all(np.isfinite(v).all() for k,v in arrays.items() if k!='ids'):raise ValueError('Nonfinite numerical forecast')
            save_npz(out,arrays);save_json(side,dict(**fields,output=digest(out)))
        receipt=json.loads(side.read_text())
        if receipt!=dict(**fields,output=digest(out)):raise ValueError('Changed conventional release')
        source[name]=receipt
        with np.load(out) as b:return {k:b[k] for k in b.files}
    features_by_site=[];labels=[];site=[];fold=[];ordered=[]
    for lab,(group,(ids,z,y)) in enumerate(batches.items()):
        projections=call(group,'receiving',ids=ids,early=z,templates=templates)
        print(group,projections['receiving_boost'].shape,flush=True)
        features_by_site.append(projections['x']);labels.append(y);site.extend([lab]*len(ids));ordered.extend(ids)
        fold.extend(int.from_bytes(hashlib.sha256(('F109/train|'+s).encode()).digest(),'big')%3 for s in ids)
    merged=dict(ids=np.array(ordered),site=np.array(site),fold=np.array(fold),y=np.concatenate(labels))
    training=stage/'conventional'/'training.npz'
    save_npz(training,dict(**merged,templates=templates))
    call('historical','historical',x=np.concatenate(features_by_site),**merged)
    save_json(stage/'conventional.json',dict(groups=source,receipt_sources=trace,registration=digest(plan),training=digest(training),
             historical_observed=int(np.isfinite(merged['y']).sum()),receiving_targets_decoded=0))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:3]))
