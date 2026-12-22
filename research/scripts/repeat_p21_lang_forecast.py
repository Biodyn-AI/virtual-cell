import csv
import io
import json
from pathlib import Path
import sys
import time
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_p21_lang_projection import cycle_markers
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def forecast(folder,adapter):
    pri=folder.parent/'p21_external_transfer_88';phase=folder.parent/'p21_external_phase_occupancy'
    native=folder/'native.npz';check=folder/'native_verified.json'
    if digest(native)!=json.loads(check.read_text())['native']:raise ValueError('Unverified original publication')
    sources=folder.parent/'sources_followup/barr_model/optical_sources/lang_external'
    with np.load(native) as b:
        begin,end=cycle_markers(b['tCCNB'])
        native_profiles={'native_prb':b['obs_pRB__nuc_median'][begin:end], 'native_p21':b['obs_p21__nuc_median'][begin:end]}
    with (sources/'competitive_cycle_lang_measurements.tsv').open() as fp:records=list(csv.DictReader(fp,delimiter='\t'))
    for tag,name in [('prb','obs_pRB__nuc_median'),('p21','obs_p21__nuc_median')]:
        obs=[r for r in records if r['observableId']==name]
        t=np.array([float(r['time']) for r in obs]);v=np.array([float(r['measurement']) for r in obs])
        if len(t)!=600 or np.any(np.diff(t)<=0) or t[0]!=0. or t[300]!=68400:raise ValueError('Different empirical cycle')
        np.testing.assert_allclose(t[300:]-68400,t[:300],rtol=0,atol=.0001);np.testing.assert_equal(v[:300],v[300:])
        native_profiles['empirical_'+tag]=np.interp(60*np.arange(1140),np.r_[t[:300],68400.],np.r_[v[:300],v[0]])
    profiles=folder/'external_profiles.npz';save_npz(profiles,native_profiles)
    durations=json.loads((phase/'phase_sources.json').read_text())['records']['RPE']['mean_hours'];worker=Path(__file__).with_name('repeat_p21_lang_projection.py')
    ids=[];qs=[];trees=[];sizes={};train=None
    for site in ('harvard','zurich'):
        p=pri/(site+'_packet.npz');model=pri/(site+'_model.npz');meta=json.loads(model.with_suffix('.json').read_text())
        if digest(p)!=meta['packet'] or digest(model)!=meta['sha256']:raise ValueError(site)
        with np.load(p) as s,np.load(model) as b:
            np.testing.assert_equal(s['ids'],b['ids']);np.testing.assert_equal(s['train_ids'],b['train_ids'])
            if train is None:train=(s['x'],s['y'])
            else:np.testing.assert_equal(train[0],s['x']);np.testing.assert_equal(train[1],s['y'])
            ids.extend(s['ids']);qs.append(s['q']);trees.append(b['values'][:,b['names'].tolist().index('extra')]);sizes[site]=len(s['ids'])
    packed=io.BytesIO();np.savez_compressed(packed,x=train[0],y=train[1],q=np.vstack(qs),extra=np.concatenate(trees),durations=durations,**native_profiles)
    recipe="""
import sys,io
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    curves={kind:(b[kind+'_prb'],b[kind+'_p21']) for kind in ('native','empirical')}
    preds=project(b['x'],b['y'],b['q'],b['extra'],curves,b['durations'])
output=io.BytesIO();np.savez_compressed(output,names=np.array(list(preds)),values=np.column_stack(list(preds.values())));sys.stdout.buffer.write(output.getvalue())
"""
    out=remote(adapter,worker.read_text()+recipe,packed.getvalue())
    with np.load(io.BytesIO(out)) as b:labels=b['names'];values=b['values']
    if values.shape!=(len(ids),12) or len(set(labels))!=12 or not np.isfinite(values).all():raise ValueError('Incomplete Lang transfer')
    start=0
    for site,size in sizes.items():
        fp=folder/(site+'_model.npz');endrow=start+size
        save_npz(fp,dict(ids=np.asarray(ids[start:endrow]),names=labels,values=values[start:endrow]));start=endrow
        save_json(fp.with_suffix('.json'),dict(output=digest(fp),packet=digest(pri/(site+'_packet.npz')),native=digest(native),
             profiles=digest(profiles),source_measurement=digest(sources/'competitive_cycle_lang_measurements.tsv'),
             original_check=digest(check),registrations=[digest(folder/'registration.md'),digest(folder/'profile_registration.md')],
             nuclear_cyclin_cycle_minutes=[begin,end],methods=12,query_p21_read=0,engine='ihor1'))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    while not (folder/'native_verified.json').exists():time.sleep(10)
    forecast(folder,Path(sys.argv[2]))
