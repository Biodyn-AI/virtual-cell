"""Measure as-issued support from historical p21 trajectories before comparing proper loss."""
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.spatial.distance import cdist
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_p53_feedback import scales
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json


def profile(x):
    return (x-x[:,-1,None])/scales(x)[:,None]


def neighbor(query,reference,same,k=16):
    if len(reference)<k+int(same):raise ValueError('Too few reference cells')
    out=np.empty(len(query))
    for start in range(0,len(query),48):
        part=query[start:start+48];d=cdist(part,reference,metric='cityblock')/query.shape[1]
        if same:d[np.arange(len(part)),start+np.arange(len(part))]=np.inf
        out[start:start+len(part)]=np.partition(d,k-1,axis=1)[:,k-1]
    return out


def run(studies,backup,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';stage=root/'p21_probability109';area=stage/'support';area.mkdir(exist_ok=True)
    if (stage/'outcomes').exists():raise ValueError('Receiving outcomes must be unopened for designation of support masks')
    spec=repo/'docs/repeat_p21_probability109_support.md';source=root/'p21_paired_5gy';early=root/'p21_probability_new_sources'
    old=json.loads((source/'issue_manifest.json').read_text())['files'];new=json.loads((early/'source_qualification.json').read_text())['groups']
    masks=json.loads((stage/'public_inputs.json').read_text())['groups'];provenance={};inputs={}
    for site,key in enumerate(('harvard_wt','darmstadt_wt_24')):
        p=checked(source/(key+'_early.npz'),old[key+'_early.npz']);provenance[key]=digest(p)
        with np.load(p) as b:inputs['ref'+str(site)]=b['early']
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    impl='import json,io,sys\nimport numpy as np\nfrom scipy.spatial.distance import cdist\n'
    impl+='\n'.join(inspect.getsource(f) for f in (scales,profile,neighbor))
    impl+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 x=profile(b['current']);home=int(b['site']);h=profile(b['ref'+str(home)]);other=profile(b['ref'+str(1-home)])
 u=neighbor(h,h,True);v=neighbor(other,other,True);same=neighbor(x,h,False);cross=neighbor(x,other,False)
out=io.BytesIO();np.savez_compressed(out,same=same,cross=cross,home_thresholds=np.quantile(u,[.9,.99]),other_thresholds=np.quantile(v,[.9,.99]));sys.stdout.buffer.write(out.getvalue())
"""
    info={}
    for j,key in enumerate(GROUPS):
        p=checked(early/(key+'_early.npz'),new[key]['packet']);provenance[key]=digest(p)
        selected=checked(stage/(key+'_public_input.npz'),masks[key]['packet'])
        with np.load(p) as b,np.load(selected) as m:
            x=b['early'];ids=b['ids'];take=m['selected'];np.testing.assert_equal(ids[take],m['ids'])
        raw=remote(adapter,impl,'support',stream_packet(**inputs,current=x,site=j%2))
        with np.load(io.BytesIO(raw)) as z:
            fields={k:z[k] for k in z.files};same=fields['same'];t=fields['home_thresholds']
        low=same>t[0];extreme=same>t[1];dest=area/(key+'.npz')
        save_npz(dest,dict(ids=ids,public=take,low=low,extreme=extreme,**fields))
        info[key]=dict(total=len(ids),low_support=int(low.sum()),extreme=int(extreme.sum()),matched=len(take),
            matched_low=int(low[take].sum()),matched_extreme=int(extreme[take].sum()),cutoffs=t.tolist(),
            receiver_median_distance=float(np.median(same)),packet=digest(dest))
    report=area/'source.json';save_json(report,dict(groups=info,sources=provenance,primary=digest(stage/'public_inputs.json'),
        registration=digest(spec),future_observations=0,implementation=digest(Path(__file__))))
    sys.path.insert(0,str(backup))
    from create_recovery import clone_or_copy,signer_fingerprint,verify_signed_receipt
    from preserve_published_manifest import preserve
    files=[*area.glob('*.npz'),report,spec,Path(__file__),repo/'tests/test_repeat_p21_probability109_support.py',repo/'scripts/repeat_p53_feedback.py']
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        stage0=Path(tmp);hashes={}
        for p in files:clone_or_copy(p,stage0/p.name);hashes[p.name]=digest(p)
        inventory=stage0/'release.sha256';inventory.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
        h=digest(inventory);snap=backup/'published_release_copies'/('p21_f109_support_'+h[:12]);preserve(stage0,snap,h,len(hashes),backup,inventory.name)
    verify_signed_receipt(snap,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    for k,v in hashes.items():checked(snap/'data'/k,v)
    save_json(area/'verified.json',dict(release=h,snapshot=str(snap),future_values=0,files=len(hashes)))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
