"""Form identical scored populations and fit the biological and conventional models on Linux."""
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata
from repeat_p21_barr_issue import remote
from repeat_p27_predict import design
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def populations(ids, wells, roles, calibration_ids, observed):
    assignment = np.flatnonzero(roles == 'calibration')
    np.testing.assert_array_equal(ids[assignment],calibration_ids)
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated physical cell')
    kept, targets, held, coverage = [], [], [], {}
    for well in np.unique(wells):
        original = np.flatnonzero(wells[assignment] == well)
        available = original[np.isfinite(observed[original])]
        receiving = np.flatnonzero((wells == well)&(roles == 'held'))
        if len(original) != 32 or not (32 <= len(receiving) <= 96):
            raise ValueError('Unexpected prospective roster')
        enough = len(available) >= 24
        coverage[well] = dict(assigned=len(original),finite=len(available),held=len(receiving),included=enough)
        if enough:
            kept.extend(assignment[available])
            targets.extend((rankdata(observed[available])-.5)/len(available))
            held.extend(receiving)
    return np.array(kept),np.array(held),np.array(targets),coverage


def packets(folder, site, stain='p27'):
    roster = folder/(site+'_roster.npz')
    labels = folder/(site+'_calibration.npz')
    proof = json.loads(labels.with_suffix('.json').read_text())
    witness = json.loads((folder/'source_restore.json').read_text())
    if (digest(roster)!=witness['rosters'][site] or digest(labels)!=proof['output'] or
            proof['query_measured'] or proof['release']!=witness['release_sha256']):
        raise ValueError('Unverified separated source and calibration read')
    with np.load(roster) as b,np.load(labels) as c:
        ids,wells,role,x = (b[k] for k in ('ids','wells','role','features'))
        train,held,y,coverage = populations(ids,wells,role,c['ids'],c['observed'])
    levels = np.unique(wells[train])
    outputs = {}
    groups = [(site+'_pooled',levels,None)]
    groups += [(f'{site}_w{j:02d}',[],well) for j,well in enumerate(levels)]
    for name,codes,well in groups:
        t = np.ones(len(train),bool) if well is None else wells[train]==well
        h = np.ones(len(held),bool) if well is None else wells[held]==well
        ti,hi = train[t],held[h]
        path = folder/(name+'_packet.npz')
        save_npz(path,dict(ids=ids[hi],train_ids=ids[ti],x=design(x[ti],wells[ti],codes),
                          q=design(x[hi],wells[hi],codes),y=y[t],train_wells=wells[ti],query_wells=wells[hi]))
        sha=digest(path)
        save_json(path.with_suffix('.json'),dict(packet=sha,roster=digest(roster),calibration=digest(labels),
                  **{'query_'+stain+'_read':0},well=well,columns=['mean_pRB','integrated_DNA','nuclear_area']+list(codes)))
        outputs[name]=sha
    save_json(folder/(site+'_packets.json'),dict(packets=outputs,coverage=coverage,issued_wells=levels.tolist()))


def issue(folder,site,adapter):
    source = folder/(site+'_pooled_packet.npz')
    signed = json.loads((folder/(site+'_packets.json')).read_text())['packets'][site+'_pooled']
    params = folder.parent/'p21_external_phase_occupancy/phase_sources.json'
    profiles = folder/'profiles.npz'
    if digest(source)!=signed or digest(profiles)!=json.loads((folder/'kinetic_verification.json').read_text())['profiles']:
        raise ValueError('Model curves or calibrated packet changed')
    with np.load(source) as b, np.load(profiles) as prof:
        x,y,q,train_well,query_well=(b[k] for k in ('x','y','q','train_wells','query_wells'))
        ids=b['ids'];train_ids=b['train_ids']
        packed=io.BytesIO()
        np.savez_compressed(packed,x=x[:,:3],y=y,q=q[:,:3],train_well=train_well,query_well=query_well,
                            durations=json.loads(params.read_text())['records']['RPE']['mean_hours'],**dict(prof))
    lang=Path(__file__).with_name('repeat_p21_lang_projection.py')
    predictor=Path(__file__).with_name('repeat_p27_predict.py')
    program=lang.read_text()+'\n'+predictor.read_text().replace('from repeat_p21_lang_projection import native_projection','')+"""
import io,sys
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    curves={k:b[k] for k in b.files if k.endswith(('_p27','_prb'))}
    bank=estimate(b['x'],b['y'],b['q'],b['train_well'],b['query_well'],curves,b['durations'])
out=io.BytesIO()
np.savez_compressed(out,names=np.array(list(bank)),values=np.column_stack(list(bank.values())))
sys.stdout.buffer.write(out.getvalue())
"""
    for attempt in range(5):
        try:
            raw=remote(adapter,program,packed.getvalue());break
        except subprocess.CalledProcessError as error:
            if error.returncode!=255 or attempt==4:raise
            time.sleep(20)
    with np.load(io.BytesIO(raw)) as out:
        names=out['names'];values=out['values']
    if (len(set(names))!=93 or values.shape!=(len(ids),len(names)) or
            not np.isfinite(values).all() or 'intact_blend' not in names):
        raise ValueError(('Invalid comparative field',len(names),values.shape))
    target=folder/(site+'_conventional.npz')
    save_npz(target,dict(ids=ids,train_ids=train_ids,names=names,values=values))
    save_json(target.with_suffix('.json'),dict(output=digest(target),packet=signed,recipes={p.name:digest(p) for p in (lang,predictor)},
              profiles=digest(profiles),durations=digest(params),models=len(names),query_p27_read=0,host='ihor1'))


if __name__=='__main__':
    folder=Path(sys.argv[2])
    if sys.argv[1]=='packets':packets(folder,sys.argv[3])
    elif sys.argv[1]=='issue':issue(folder,sys.argv[3],Path(sys.argv[4]))
    else:raise ValueError(sys.argv[1])
