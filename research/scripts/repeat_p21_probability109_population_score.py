"""Rescore issued population, whole-mechanism and all registered distributions on identical nuclei."""
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
from repeat_p21_missingness_bounds import contrast_bounds,report_bounds
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability109_score import resample_losses,summarize
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def run(studies,backup,repo):
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    stage=studies/'2026-12-07-repeat-erk-akt-feasibility/p53/p21_probability109';area=stage/'population'
    while not (stage/'results.json').is_file() or not (area/'verified.json').is_file():time.sleep(20)
    proof=json.loads((area/'verified.json').read_text());release=Path(proof['snapshot'])
    verify_signed_receipt(release,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    pre=json.loads(checked(release/'data/banks/issued.json',proof['issued']).read_text())
    registered=json.loads((stage/'results.json').read_text());review={};summary={};conditional={}
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    worker="import numpy as np,json,sys,io\nLEVELS=np.arange(1,10)/10\nALPHA=.05/(109*110)\n"
    worker+='\n'.join(inspect.getsource(f) for f in (resample_losses,summarize,contrast_bounds,report_bounds))
    worker+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    q=b['q'];t=b['t'];s=b['s'];last=b['last'];names=b['names'].tolist();seen=np.isfinite(t)
    record=summarize(t[seen],last[seen],s[seen],q[seen],names,int(b['draws']),fields=b['fields'][seen])
    if int(b['draws'])<100000:
        bounds=report_bounds(q,(t-last)/s,names)
        record['missing_outcomes']=bounds['expanded']
print(json.dumps(record,allow_nan=False))
"""
    for g in GROUPS:
        record=pre['groups'][g];path=checked(release/'data/banks'/(g+'.npz'),record['output'])
        with np.load(path) as a:
            population=a['forecasts'];pop_names=['population_'+v for v in a['names'].tolist()];all_ids=a['ids']
        with np.load(checked(stage/'outcomes'/(g+'.npz'),registered['groups'][g]['full']['outcome'])) as t:
            np.testing.assert_equal(all_ids,t['ids']);target=t['target']
        field=np.full(len(all_ids),'',dtype='<U90')
        if g=='harvard_10':
            control_area=stage/'no_kinetic_features';control=json.loads((control_area/'issued.json').read_text())
            with np.load(checked(control_area/'harvard_10_fields.npz',control['files']['harvard_10_fields.npz'])) as f:
                np.testing.assert_equal(f['ids'],all_ids);field=f['fields']
        rowmap=dict(zip(all_ids,range(len(all_ids))))
        review[g]={};summary[g]={}
        for c in ('matched','full'):
            orig=registered['groups'][g][c];label=g+'_'+c+'.npz'
            with np.load(checked(stage/'issued'/label,orig['forecast'])) as b,np.load(checked(stage/'no_kinetic_features'/label,orig['control'])) as m:
                np.testing.assert_equal(b['ids'],m['ids']);rows=np.array([rowmap[n] for n in b['ids']])
                q=(population[rows]-b['last'][:,None,None])/b['scale'][:,None,None]
                q=np.concatenate([b['normalized'],m['normalized'][:,None,:],q],axis=1)
                names=b['names'].tolist()+['whole_kinetic_feature_removal']+pop_names
                values=dict(q=q,t=target[rows],s=b['scale'],last=b['last'],names=np.array(names),fields=field[rows])
            scored=json.loads(remote(adapter,worker,'score',stream_packet(**values,draws=4096)))
            if scored['observed']!=orig['observed']:raise ValueError('Different target mask')
            # Verify every remote score with an alternate absolute-value expression.
            seen=np.isfinite(values['t']);err=(values['t'][seen]-values['last'][seen])/values['s'][seen]
            delta=err[:,None,None]-q[seen];levels=np.arange(1,10)/10
            alternate=(abs(delta)/2+(levels-.5)*delta).mean((0,2))
            expected=[scored['metrics'][m]['normalized_pinball'] for m in names]
            np.testing.assert_allclose(alternate,expected,rtol=0,atol=1e-10)
            for name in orig['metrics']:
                np.testing.assert_allclose(orig['metrics'][name]['normalized_pinball'],scored['metrics'][name]['normalized_pinball'],rtol=0,atol=1e-10)
            scored['issued']=len(rows);scored['maximum_score_difference']=float(max(abs(alternate-expected)))
            review[g][c]=scored
            summary[g][c]=dict(expanded=scored['expanded'],issued=len(rows),observed=scored['observed'],
                revised_competitors={n:scored['metrics'][n] for n in pop_names},missing_outcomes=scored['missing_outcomes'])
            if g in GROUPS[:2] and c=='matched':conditional[g]=values
    adjusted={}
    if min(review[g]['matched']['expanded']['gain'] for g in GROUPS[:2])>1e-12:
        for g,values in conditional.items():
            adjusted[g]=json.loads(remote(adapter,worker,'score',stream_packet(**values,draws=1000000)))['expanded']
    save_json(area/'results.json',dict(groups=review,primary_adjusted=adjusted,issue=proof['release'],registration=digest(stage/'results.json')))
    save_json(repo/'results/repeat_p21_probability109_population_summary.json',
              dict(groups=summary,primary_adjusted=adjusted,full=digest(area/'results.json')))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
