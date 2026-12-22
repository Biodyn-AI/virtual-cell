"""Issue all phase-weighted transfer forecasts from an independent physical timing workbook."""
import io
import json
from pathlib import Path
import sys
import numpy as np
from openpyxl import load_workbook
from repeat_p21_barr_issue import remote
from repeat_p21_phase_occupancy import phase_mass
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

SOURCE='d9dbacf954acd94593ad8a4fb4d5d00eba7634fab43d243f6a20c9e02b3f9081'
MODES=('intact','clearance_disabled','p53_disabled')


def issue(folder,adapter):
    source=folder.parent/'sources_followup/barr_model/optical_sources/chao_figure1_native.xlsx'
    if digest(source)!=SOURCE:raise ValueError('Different cell-cycle archive')
    workbook=load_workbook(source,read_only=True,data_only=True)
    records={};source_arrays={};mass={}
    for site,expected in [('RPE',125),('U2OS',130)]:
        sheet=workbook[site];rows=iter(sheet.values);labels=next(rows)
        if [labels[i] for i in [3,4,5,7]]!=['birth','S starts','S end','cytokinesis']:raise ValueError(site)
        durations=[];indices=[]
        for i,row in enumerate(rows,2):
            bounds=[row[j] for j in [3,4,5,7]]
            if all(isinstance(v,(float,int)) for v in bounds) and np.min(np.diff(bounds))>0:
                dt=np.diff(bounds)/6.
                if isinstance(row[9],(float,int)) and isinstance(row[10],(float,int)):
                    np.testing.assert_allclose(dt[:2],[row[9],row[10]],atol=1e-10)
                indices.append(i);durations.append(dt)
        if len(durations)!=expected:raise ValueError('Changed native complete-cycle roster')
        durations=np.asarray(durations);rate,w=phase_mass(durations)
        mass[site.lower()]=w
        source_arrays[site+'_rows']=indices;source_arrays[site+'_hours']=durations
        records[site]=dict(n=len(durations),mean_hours=durations.mean(axis=0).tolist(),growth_rate_per_hour=rate,
                           balanced_occupancy=w.tolist(),uncorrected_time_fraction=(durations.sum(axis=0)/durations.sum()).tolist())
    workbook.close()
    prior=folder.parent/'p21_external_transfer_88';f87=folder.parent/'cross_sectional_87';native=f87/'native.npz'
    with np.load(native) as b:curves=dict(b)
    records['simulated']={}
    for k,s in curves.items():
        phase=np.where(s[:,3]<.01,0,np.where(s[:,3]<1.,1,2))
        records['simulated'][k]=dict(points=np.bincount(phase,minlength=3).tolist(),completed_range=[float(s[phase==2,3].min()),float(s[phase==2,3].max())])
    source_bank=folder/'duration_source.npz';save_npz(source_bank,source_arrays)
    save_json(folder/'phase_sources.json',dict(workbook=digest(source),native=digest(native),durations=digest(source_bank),
                                              protocol=digest(folder/'registration.md'),records=records))
    inputs={};names=None;counts={};all_q=[];all_prior=[];all_ids=[];worker=Path(__file__).with_name('repeat_p21_phase_occupancy.py')
    for site in ('harvard','zurich'):
        p=prior/(site+'_packet.npz');c=prior/(site+'_model.npz');cert=json.loads(c.with_suffix('.json').read_text())
        if digest(p)!=cert['packet'] or digest(c)!=cert['sha256'] or digest(native)!=cert['native']:raise ValueError(site)
        with np.load(p) as payload,np.load(c) as b:
            np.testing.assert_equal(payload['ids'],b['ids']);np.testing.assert_equal(payload['train_ids'],b['train_ids'])
            if names is not None:np.testing.assert_equal(names,b['names']);np.testing.assert_equal(inputs['x'],payload['x']);np.testing.assert_equal(inputs['y'],payload['y'])
            names=b['names'];inputs['x']=payload['x'];inputs['y']=payload['y'];all_q.append(payload['q']);all_prior.append(b['values']);all_ids.extend(b['ids']);counts[site]=len(payload['q'])
    stream=io.BytesIO();np.savez_compressed(stream,**inputs,**curves,**mass,q=np.vstack(all_q),direct_values=np.vstack(all_prior),direct_names=names)
    code="""
import sys,io
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    curves={k:b[k] for k in ('intact','clearance_disabled','p53_disabled')}
    priors=dict(uniform=None,rpe=b['rpe'],u2os=b['u2os'])
    directs=dict(zip(b['direct_names'].tolist(),b['direct_values'].T))
    predictions=corrected_bank(b['x'],b['y'],b['q'],curves,priors,directs)
s=io.BytesIO();np.savez_compressed(s,names=np.array(list(predictions)),values=np.column_stack(list(predictions.values())));sys.stdout.buffer.write(s.getvalue())
"""
    issued=remote(adapter,worker.read_text()+code,stream.getvalue())
    with np.load(io.BytesIO(issued)) as b:labels=b['names'];v=b['values']
    if len(set(labels))!=31 or v.shape!=(len(all_ids),31) or not np.isfinite(v).all():raise ValueError('Incomplete phase-weighted field')
    start=0
    for site,count in counts.items():
        bank=folder/(site+'_model.npz');stop=start+count;save_npz(bank,dict(ids=np.asarray(all_ids[start:stop]),names=labels,values=v[start:stop]));start=stop
        save_json(bank.with_suffix('.json'),dict(output=digest(bank),preregistered_inputs=digest(prior/(site+'_packet.npz')),
            original_competitors=digest(prior/(site+'_model.npz')),native=digest(native),phase=digest(source_bank),
            registration=digest(folder/'registration.md'),source_code=digest(worker),methods=31,query_p21_read=0,issuing_host='ihor1'))
    print(json.dumps(records),flush=True)


if __name__=='__main__':issue(Path(sys.argv[1]),Path(sys.argv[2]))
