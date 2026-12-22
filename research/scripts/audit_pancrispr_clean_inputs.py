"""Audit the new development snapshot and forecast input partitions without touching held outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from pancrispr_independent import official_matrix
from pancrispr_independent_refit import hash_file


def official_batches(folder,ids,genes):
    ids=list(ids);assembled=np.full((len(ids),len(genes)),np.nan);covered=set()
    for path in sorted(folder.glob('batch-*')):
        request=json.loads((path/'requests.json').read_text());shared=request['samples']
        if covered.intersection(shared) or not set(shared)<=set(ids):raise ValueError('Missing or repeated batch samples')
        values,_=official_matrix(path,shared,genes);assembled[[ids.index(s) for s in shared]]=values;covered.update(shared)
    if covered!=set(ids):raise ValueError('Missing batch samples')
    return assembled


def audit(root,study):
    clean=study/'clean_refit';source='2026-12-05-pancrispr-landmark';previous=root/'analyses'/source
    entry=json.loads((study/'refit_training.json').read_text());omit=set(entry['historical_excluded_patients']);expected=set(entry['training_patients'])
    with np.load(clean/'development.npz') as u,np.load(previous/'history.npz') as h,np.load(clean/'native_bridges.npz') as bridge,np.load(study/'inputs.npz') as query:
        if set(u['patients'])!=expected or expected&omit or set(query['patients'])-omit:raise ValueError('Historical contamination')
        lookup={k:i for i,k in enumerate(h['patients'])};actual_rows=[lookup[k] for k in u['patients']];gene_order={k:i for i,k in enumerate(h['targets'])};cols=[gene_order[k] for k in u['genes']]
        # The model builder independently decoded permitted original CSV lines.
        # This audit contrasts only those permitted cells with their saved historical
        # aggregates. No coefficients or held outcomes are read from older models.
        np.testing.assert_equal(u['x'],h['train_pilot'][actual_rows])
        np.testing.assert_equal(u['y'],h['train_y'][np.ix_(actual_rows,cols)])
        E=u['cpatients'];non=u['noncontrol'];np.testing.assert_equal(non,~np.isin(u['patients'],E))
        for tag in ('full','control'):
            if set(bridge[tag+'_patients'])&omit:raise ValueError('Excluded donor in CERES bridge')
        if set(bridge['control_patients'])&set(E):raise ValueError('Control donor in calibration-prediction CERES bridge')
        pilot=official_batches(root/'source-archives'/study.name/'pilot-responses',query['ids'],query['pilot'])
        np.testing.assert_equal(pilot.astype('f4'),query['fitness'])
        for lib in set(u['clibs']):
            ix=u['clibs']==lib;v,_=official_matrix(root/'source-archives'/source/('paired-controls-'+lib),u['cids'][ix],np.r_[u['pilot'],u['genes']]);np.testing.assert_equal(v.astype('f4'),u['cvalues'][ix])
        replay={}
        for tag in ('control','query'):
            with np.load(clean/(tag+'_rf_job.npz')) as job,np.load(clean/(tag+'_rf.npz')) as saved:
                parts=u['noncontrol'] if tag=='control' else np.ones(len(u['patients']),bool);x=u['x'][parts];fill=np.nanmedian(x,axis=0);train=np.where(np.isfinite(x),x,fill);np.testing.assert_equal(train,job['train'])
                y=u['y'][parts];np.testing.assert_equal(y,job['y']);genes=job['genes'];g=sorted(range(len(genes)),key=lambda i:hashlib.sha256(('check-avana-refit:'+genes[i]).encode()).digest())[:12]
                colset=job['features'];trees=job['tree_counts'];q=job['query'];forecast=saved['predictions'];errs=[]
                for i in g:
                    keep=np.isfinite(y[:,i]);use=colset[i][colset[i]>=0];seed=int(hashlib.sha256(('pancrispr-goloco-refit-v1:'+genes[i]).encode()).hexdigest()[:8],16)
                    m=RandomForestRegressor(n_estimators=int(trees[i]),max_depth=7,min_samples_leaf=5,max_features='log2',random_state=seed,n_jobs=1).fit(train[keep][:,use],y[keep,i])
                    errs.append(float(abs(m.predict(q[:,use]).astype('f4')-forecast[:,i]).max()))
                if max(errs)>1e-6:raise ValueError('Independent clean forest differs')
                replay[tag]=dict(donors=len(train),rows=len(q),targets=len(g),max_delta=max(errs))
        out=dict(historical_patients=len(expected),excluded=len(omit),source_inputs_exact=int(u['x'].size+u['y'].size),verified_control_sources=len(E),recipient_pilot_exact=True,
                 bridge_seen_full=len(bridge['full_patients']),bridge_seen_control=len(bridge['control_patients']),forest_replay=replay,
                 identity_sha256=hash_file(study/'refit_training.json'),development_sha256=hash_file(clean/'development.npz'))
    (clean/'independent_input_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('study',type=Path);q=p.parse_args();audit(q.root,q.study)
