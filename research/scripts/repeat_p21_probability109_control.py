"""Issue a matched control with every physical forcing/clearance feature removed."""
import inspect
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import loadmat
from repeat_p21_probability109 import boost_quantiles,historical,lab_weights,weights
from repeat_p21_probability109_issue import SOURCE,checked,native_deciles,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_p21_paired_radiation_overlap import match_background_offsets
from repeat_p53_feedback import features,scales
from repeat_p53_nutlin_source import native_variable,numeric_at
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def optical_only(z):
    field=np.zeros(len(z),dtype=int)
    return np.column_stack([features(z,field),z[:,-1]/scales(z)])


def local_control(z):
    design=[];labels=[]
    for stop in range(6,11):
        history=z[:,:stop];design.append(optical_only(history))
        labels.append((z[:,stop+5]-history[:,-1])/scales(history))
    return boost_quantiles(np.concatenate(design),np.concatenate(labels),optical_only(z))


def extra_fields(root,folder):
    mat=root/'harvard/MS2_analysis_scripts_20200603/M20170724_dataMatrices_final.mat'
    annotation=loadmat(mat,variable_names=['annotation'],simplify_cells=True)['annotation']
    if set(annotation[:,0])!={'M20170724_4_10Gy'}:raise ValueError('Different dose or acquisition')
    i,j=np.broadcast_arrays(np.arange(len(annotation))[:,None],(np.arange(1,17)*4-1)[None,:])
    optical=numeric_at(native_variable(mat,'traces_Texas'),(i,j))
    packet=root/'p21_probability_new_sources/harvard_10_early.npz'
    with np.load(packet) as b:
        m=match_background_offsets(b['early'],optical);seen=m>=0
        fields=np.full(len(m),'',dtype='<U90');cells=fields.copy()
        fields[seen]=[f'{g}_field{f}' for g,f,c in annotation[m[seen]]]
        cells[seen]=[f'{g}_field{f}_cell{c}' for g,f,c in annotation[m[seen]]]
        if len(set(cells[seen]))!=seen.sum():raise ValueError('Duplicate physical identity')
        out=folder/'harvard_10_fields.npz';save_npz(out,dict(ids=b['ids'],fields=fields,cells=cells,mat_row=m))
    save_json(folder/'harvard_10_fields.json',dict(early=digest(packet),source=digest(mat),output=digest(out),
        matched=int(seen.sum()),fields=len(set(fields[seen])),native_p21_clocks=list(range(1,17)),receiving_p53_values=0))


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109';area=stage/'conventional'
    old=root/'p21_paired_5gy';extra=stage/'no_kinetic_features';extra.mkdir(exist_ok=True)
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    supplement=repo/'docs/repeat_p21_probability109_control.md';spec=digest(supplement)
    extra_fields(root,extra)
    base=json.loads((stage/'conventional.json').read_text());earlier=json.loads((stage/'public_inputs.json').read_text())
    source_manifest=json.loads((old/'issue_manifest.json').read_text())['files']
    funcs=(scales,features,optical_only,boost_quantiles,local_control,historical,lab_weights,weights)
    implementation="import sys,io\nimport numpy as np\nfrom sklearn.ensemble import HistGradientBoostingRegressor\nfrom sklearn.neighbors import NearestNeighbors\nfrom sklearn.linear_model import Ridge\nfrom scipy.optimize import minimize\nLEVELS=np.arange(1,10)/10\n"
    implementation+='\n'.join(inspect.getsource(f) for f in funcs)
    implementation+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    if sys.argv[1]=='receiving':out=dict(receiving=local_control(b['early']))
    elif sys.argv[1]=='historical':out=historical(b['x'],b['y'],b['site'],b['fold'])
    elif sys.argv[1]=='stack':
        history=(b['site']<2)&np.isfinite(b['y']);cube=b['cube'];w=weights(cube[history],b['y'][history],b['site'][history])
        out=dict(w=w,distribution=np.einsum('nmq,m->nq',cube[b['site']>=2],w))
    else:raise ValueError('Unknown job')
stream=io.BytesIO();np.savez_compressed(stream,**out);sys.stdout.buffer.write(stream.getvalue())
"""
    import hashlib
    sha=hashlib.sha256(implementation.encode()).hexdigest();files={};seals={}
    def submit(name,mode,**values):
        dest=extra/(name+'.npz');side=dest.with_suffix('.json')
        payload=stream_packet(**values);inputs=hashlib.sha256(payload).hexdigest()
        if not side.is_file():
            buf=remote(adapter,implementation,mode,payload)
            with np.load(io.BytesIO(buf)) as reply:save_npz(dest,{k:reply[k] for k in reply.files})
            save_json(side,dict(inputs=inputs,source=sha,output=digest(dest),registration=spec))
        r=json.loads(side.read_text())
        if r!=dict(inputs=inputs,source=sha,output=digest(dest),registration=spec):raise ValueError('Changed nonmechanistic control')
        files[dest.name]=digest(dest);files[side.name]=digest(side)
        with np.load(dest) as b:return {k:b[k] for k in b.files}
    x=[];within=[];last=[];scale=[]
    with np.load(checked(area/'training.npz',base['training'])) as b:tr={k:b[k] for k in ('site','y','ids','fold')}
    for j,g in enumerate(SOURCE+GROUPS):
        p=old/(g+'_early.npz') if j<2 else root/'p21_probability_new_sources'/(g+'_early.npz')
        checked(p,source_manifest[p.name] if j<2 else earlier['groups'][g]['source'])
        with np.load(p) as b:
            z=b['early'];np.testing.assert_equal(b['ids'],tr['ids'][tr['site']==j])
        with np.load(checked(area/(g+'.npz'),base['groups'][g]['output'])) as b:
            np.testing.assert_equal(b['x'][:,:-2],optical_only(z));x.append(b['x'][:,:-2]);last.append(b['last']);scale.append(b['scale'])
        within.append(submit(g+'_early','receiving',early=z)['receiving'])
    common=submit('source','historical',x=np.concatenate(x),**{k:tr[k] for k in ('y','site','fold')})
    q=[common['neighbors'],common['historical_boost'],np.concatenate(within)]
    last=np.concatenate(last);scale=np.concatenate(scale);model=['neighbors','historical_boost','receiving_boost']
    for cohort in ('full','matched'):
        public={k:[] for k in ('chronos2','chronos3')};chosen=[]
        if cohort=='matched':
            while not all((stage/'public'/(g+'_'+e+'.json')).is_file() for g in GROUPS for e in public):time.sleep(20)
        for j,g in enumerate(SOURCE+GROUPS):
            rows=np.flatnonzero(tr['site']==j)
            if cohort=='matched':
                if j>=2:
                    packet=checked(stage/(g+'_public_input.npz'),earlier['groups'][g]['packet'])
                    with np.load(packet) as b:rows=rows[b['selected']]
                for e in public:
                    if j<2:
                        path=old/'public'/(g+'_'+e+'_p21.npz');checked(path,source_manifest[str(path.relative_to(old))]);key='step6_quantiles'
                    else:
                        path=stage/'public'/(g+'_'+e+'.npz');r=json.loads(path.with_suffix('.json').read_text());checked(path,r['bank'])
                        if r['packet']!=digest(packet):raise ValueError('Changed public rows')
                        key='terminal'
                    native=native_deciles(path,tr['ids'][rows],key)
                    public[e].append(np.sort((native-last[rows,None])/scale[rows,None],axis=1))
            chosen.extend(rows)
        chosen=np.array(chosen);members=[a[chosen] for a in q];names=model.copy()
        if cohort=='matched':members.extend(np.concatenate(v) for v in public.values());names.extend(public)
        output=submit(cohort+'_stack','stack',cube=np.stack(members,axis=1),site=tr['site'][chosen],y=tr['y'][chosen])
        receiving=chosen[tr['site'][chosen]>=2];seals[cohort]=dict(zip(names,output['w'].tolist()))
        for j,g in enumerate(GROUPS,start=2):
            use=tr['site'][receiving]==j;path=extra/(g+'_'+cohort+'.npz')
            save_npz(path,dict(ids=tr['ids'][receiving[use]],normalized=output['distribution'][use]))
            files[path.name]=digest(path)
    for name in ('harvard_10_fields.npz','harvard_10_fields.json'):files[name]=digest(extra/name)
    save_json(extra/'issued.json',dict(registration=spec,code=digest(Path(__file__)),files=files,weights=seals,receiving_endpoints=0))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:3]))
