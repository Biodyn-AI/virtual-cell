"""Measure whether unobserved tracks could change the historical probability comparison."""
import inspect
import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_missingness_bounds import contrast_bounds
from repeat_p21_probability import NOMINEE
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def historical_bounds(issued,seen,metrics,nominee):
    names=issued['names'].tolist();shapes=issued['shape_names'].tolist();direct=issued['direct_names'].tolist()
    s,n=nominee.split('/');points=issued['points'][~seen];curves=issued['shapes'][:,~seen];width=issued['width'][~seen,None]
    prediction=(curves[shapes.index(s)]+points[:,names.index(n),None])/width
    frozen=metrics[nominee]['normalized_pinball'];all_p={}
    def one(name,q):
        if name==nominee:return
        known=(metrics[name]['normalized_pinball']-frozen)*int(seen.sum())
        lo,hi=contrast_bounds(prediction,q/width)
        all_p[name]=dict(lower=float((known+lo.sum())/len(seen)),upper=float((known+hi.sum())/len(seen)))
    for k,name in enumerate(direct):one(name+'/native',issued['direct'][k,~seen])
    for j,s in enumerate(shapes):
        for i,n in enumerate(names):one(s+'/'+n,points[:,i,None]+curves[j])
    assert len(all_p)==len(metrics)-1
    lower=min(all_p,key=lambda k:all_p[k]['lower']);upper=min(all_p,key=lambda k:all_p[k]['upper'])
    return dict(issued=len(seen),unobserved=int(sum(~seen)),lower=all_p[lower]['lower'],lower_rival=lower,
                conservative_upper=all_p[upper]['upper'],upper_rival=upper,pairs=all_p)


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';hist=root/'p21_probabilistic_development';native=root/'p21_paired_5gy'
    out=root/'p21_historical_driver_diagnosis';out.mkdir(exist_ok=True)
    records=json.loads((hist/'results.json').read_text());source=json.loads((hist/'recovery.json').read_text());verified={}
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    worker="import numpy as np,sys,json,io\nLEVELS=np.arange(1,10)/10\n"
    worker+=inspect.getsource(contrast_bounds)+'\n'+inspect.getsource(historical_bounds)
    worker+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    info=historical_bounds(b,b['seen'],json.loads(str(b['metrics'])),str(b['nominee']))
print(json.dumps(info,allow_nan=False))
"""
    for g,r in records['groups'].items():
        with np.load(checked(hist/(g+'_issued.npz'),r['output'])) as b,np.load(checked(native/(g+'_outcomes.npz'),r['outcome'])) as t:
            np.testing.assert_equal(b['ids'],t['ids'])
            metrics={k:{'normalized_pinball':v['normalized_pinball']} for k,v in r['scores']['metrics'].items()}
            take=('points','shapes','direct','width','names','shape_names','direct_names')
            payload=stream_packet(**{k:b[k] for k in take},seen=t['observed'],metrics=json.dumps(metrics),nominee=NOMINEE)
        verified[g]=json.loads(remote(adapter,worker,'bounds',payload))
    release=dict(groups=verified,source=source['release'],registration_mode='historical secondary sensitivity',
        code=digest(Path(__file__)),new_optical_targets=0)
    save_json(out/'historical_missingness.json',release)
    summary={g:{n:v for n,v in s.items() if n!='pairs'} for g,s in verified.items()}
    save_json(repo/'results/repeat_p21_historical_missingness_summary.json',
              dict(groups=summary,complete=digest(out/'historical_missingness.json'),source=source['release']))
    return summary


if __name__=='__main__':print(json.dumps(run(*(Path(p).resolve() for p in sys.argv[1:3])),indent=2))
