"""Transfer the 86 frozen conventional and mechanistic forecasts to Cambridge on Linux."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def issue(folder,adapter):
    p53=folder.parent
    phase=p53/'p21_external_phase_occupancy'
    lang=p53/'p21_external_lang'
    prior=p53/'p21_external_transfer_88'
    packet=folder/'cambridge_packet.npz'
    meta=json.loads(packet.with_suffix('.json').read_text())
    if digest(packet)!=meta['packet'] or meta['query_p21_read']!=0:raise ValueError('Different receiving packet')
    with np.load(packet) as b:
        x,y,q,ids=(b[k] for k in ('x','y','q','ids'))
    sources=[prior,phase,lang]
    reference=prior/'harvard_packet.npz'
    with np.load(reference) as b:
        np.testing.assert_equal(b['x'],x);np.testing.assert_equal(b['y'],y)
        # A fixed optical reference sent through the same call checks all 86 original methods.
        nref=32; historical=b['q'][:nref];ref_ids=b['ids'][:nref]
    payload=dict(x=x,y=y,q=np.vstack([historical,q]))
    native=p53/'cross_sectional_87/native.npz'
    timing=phase/'phase_sources.json';timing_info=json.loads(timing.read_text())
    profiles=lang/'external_profiles.npz';lang_info=json.loads((lang/'harvard_model.json').read_text())
    if digest(native)!=timing_info['native'] or digest(profiles)!=lang_info['profiles']:raise ValueError('Different published model inputs')
    with np.load(native) as b:payload.update({k:b[k] for k in ('intact','clearance_disabled','p53_disabled')})
    with np.load(profiles) as b:payload.update(dict(b))
    for cell in ('RPE','U2OS'):payload[cell]=timing_info['records'][cell]['balanced_occupancy']
    payload['durations']=timing_info['records']['RPE']['mean_hours']
    stream=io.BytesIO();np.savez_compressed(stream,**payload)
    code=[Path(__file__).with_name(k) for k in ('repeat_p21_external_model.py','repeat_p21_phase_occupancy.py','repeat_p21_lang_projection.py')]
    recipe="""
import io,sys
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
    x,y,q=(b[k] for k in ('x','y','q'))
    curves={k:b[k] for k in ('intact','clearance_disabled','p53_disabled')}
    bank,_=estimate(x,y,q,curves)
    phase=corrected_bank(x,y,q,curves,dict(uniform=None,rpe=b['RPE'],u2os=b['U2OS']),bank)
    profile={k:(b[k+'_prb'],b[k+'_p21']) for k in ('native','empirical')}
    lang=project(x,y,q,bank['extra'],profile,b['durations'])
    combined={**bank,**phase,**lang}
    out=io.BytesIO()
    np.savez_compressed(out,names=np.array(list(combined)),values=np.column_stack(list(combined.values())))
    sys.stdout.buffer.write(out.getvalue())
"""
    received=remote(adapter,'\n'.join(p.read_text() for p in code)+recipe,stream.getvalue())
    with np.load(io.BytesIO(received)) as b:names=b['names'];values=b['values']
    if len(set(names))!=86 or values.shape!=(len(q)+nref,86) or not np.isfinite(values).all():raise ValueError('Incomplete competitor field')
    direct={str(k):i for i,k in enumerate(names)}
    differences={}
    for scope in sources:
        ref=scope/'harvard_model.npz';previous=json.loads(ref.with_suffix('.json').read_text())
        if digest(ref)!=previous.get('sha256',previous.get('output')):raise ValueError('Different historical model output')
        with np.load(ref) as b:
            np.testing.assert_equal(ref_ids,b['ids'][:nref])
            actual=values[:nref,[direct[k] for k in b['names']]]
            np.testing.assert_allclose(actual,b['values'][:nref],rtol=0,atol=2e-8)
            differences[scope.name]=float(np.max(np.abs(actual-b['values'][:nref])))
    dest=folder/'cambridge_conventional.npz'
    save_npz(dest,dict(ids=ids,names=names,values=values[nref:],reference_ids=ref_ids,reference_values=values[:nref]))
    save_json(dest.with_suffix('.json'),dict(output=digest(dest),input=digest(packet),source=digest(reference),native=digest(native),
             duration_input=digest(timing),lang_profiles=digest(profiles),recipes={p.name:digest(p) for p in code},
             model_count=len(names),rows=len(ids),historical_max_error=differences,query_p21_read=0,host='ihor1'))


if __name__=='__main__':issue(Path(sys.argv[1]),Path(sys.argv[2]))
