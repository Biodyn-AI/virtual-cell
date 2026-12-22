"""Compare the portable all-method forecast cube to three independently frozen source banks."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
from pancrispr_independent_refit import hash_file


def verify(root):
    a=root/'analyses'/'2026-12-05-pancrispr-symmetric';p=a/'portable-union';stats={}
    with np.load(a/'portable_verification_complete.npz') as z:
        names=z['methods'].tolist();genes=z['genes'].tolist();ids=z['ids'].tolist();matrix=z['forecasts'];index={g:i for i,g in enumerate(genes)}
        if len(set(names))!=142:raise ValueError('Wrong number of declared methods')
        for cohort in ('2026-12-05-pancrispr-landmark','2026-12-05-pancrispr-second'):
            with np.load(root/'analyses'/cohort/'global_forecasts.npz') as source:
                rows=[ids.index(k) for k in source['ids']];cols=[index[k] for k in source['genes']];take=np.ix_(rows,cols)
                stats[cohort]={k:float(np.max(np.abs(matrix[names.index(k)][take]-v))) for k,v in zip(source['methods'],source['forecasts'])}
        for filename,tag in [('symmetric_forecasts','symmetric'),('source_ablation','conditional_removals')]:
            with np.load(a/(filename+'.npz')) as source:
                stats[tag]={k:float(np.max(np.abs(matrix[names.index('symmetric_'+k)]-v))) for k,v in zip(source['names'],source['forecasts']) if tag=='symmetric' or k.startswith('without_')}
    errors={k:max(v.values()) for k,v in stats.items()}
    if max(errors.values())>=3e-6:raise ValueError(errors)
    archive=a/'all_source_predictor.tar.gz';files=['README.md','parameters.json','parameters.npz','calibration.npz','union.npz','refit_author_query.npz','predict_pancrispr_landmark.py','predict_pancrispr_library.py','predict_pancrispr_union.py','pancrispr_forest_reader.py','pancrispr_independent_refit.py','example_query.npz']
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for name in files:tar.add(p/name,arcname=name)
    with tarfile.open(archive) as tar:
        for member in tar:
            h=hashlib.sha256()
            with tar.extractfile(member) as f:
                for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
            if h.hexdigest()!=hash_file(p/member.name):raise ValueError('Portable archive member changed')
    report=dict(methods=len(names),cohorts=2,patients=len(ids),genes=len(genes),digest=hash_file(archive),bytes=archive.stat().st_size,
                original_archive_md5='3811e49729e22d3146d2d57c04f0834c',maximum_differences=errors,by_method=stats,
                direct_new_query=json.loads((a/'portable_direct_replay.json').read_text()))
    (a/'portable_union_replay.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ('by_method','direct_new_query')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();verify(args.root)
