"""Verify a complete reserve forecast cube against its registered query and write its pre-outcome receipt."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from pancrispr_independent_refit import hash_file


def seal(study,model,rf_file='union_rf_cache.npz'):
    filename=study/'reserve_forecasts.npz';target=study/'reserve_forecast_seal.json'
    if target.exists():raise FileExistsError(target)
    with np.load(filename) as b,np.load(study/'inputs.npz') as q,np.load(model/'calibration.npz') as reference:
        for key in ('ids','patients','tissues','primary','library'):np.testing.assert_equal(b[key],q[key])
        np.testing.assert_equal(b['genes'],reference['genes']);np.testing.assert_equal(b['eligible'],reference['eligible'])
        ids=b['ids'];names=b['methods'].tolist();budgets=b['budgets'].tolist();cube=b['forecasts'];eligible=b['eligible']
        if cube.shape!=(142,len(ids),len(eligible)) or len(set(names))!=142 or len(set(ids))!=len(ids) or not np.isfinite(cube).all():raise ValueError('Incomplete union forecast cube')
        for key,method in [('fitness','symmetric_unrestricted_fitted'),('pooled','symmetric_unrestricted_pooled')]:np.testing.assert_equal(b[key],cube[names.index(method)])
        hashes={name:hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest() for name,pred in zip(names,cube)}
        receipt=dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=hash_file(filename),query_sha256=hash_file(study/'inputs.npz'),model_manifest_sha256=hash_file(model/'parameters.json'),
                actual_rf_job_sha256=hash_file(study/'union_rf_job.npz'),actual_rf_cache=rf_file,actual_rf_cache_sha256=hash_file(study/rf_file),publisher_md5='3811e49729e22d3146d2d57c04f0834c',
                methods=len(names),samples=len(ids),genes=len(eligible),shared_eligible=int(eligible.sum()),registered_primary_donors=int(q['primary'].sum()),
                primary='symmetric_unrestricted_fitted',pooled='symmetric_unrestricted_pooled',
                numerical_duplicates=['symmetric_replayed_project_fitted','symmetric_replayed_project_pooled'],
                per_method_float32_sha256=hashes,method_budgets=dict(zip(names,budgets)),sample_ids=ids.tolist(),gene_axis_sha256=hashlib.sha256(('\n'.join(b['genes'])+'\n').encode()).hexdigest())
    target.write_text(json.dumps(receipt,indent=2)+'\n');print({k:v for k,v in receipt.items() if k in ('utc','forecast_sha256','methods','samples','genes','shared_eligible','registered_primary_donors')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('model',type=Path);p.add_argument('--rf-file',default='union_rf_cache.npz');a=p.parse_args();seal(a.study,a.model,a.rf_file)
