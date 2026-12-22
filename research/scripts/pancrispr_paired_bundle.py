"""Archive the refitted project-only predictor and reproduce both clean library branches."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import numpy as np
from organoid_trplet import digest
from pancrispr_paired_library_census import STUDY


def build(root):
    project=Path(__file__).resolve().parents[1];s=root/'analyses'/STUDY;d=s/'clean_refit';out=s/'portable';out.mkdir(exist_ok=True)
    with np.load(d/'paired_forecasts.npz') as f:
        np.savez_compressed(out/'route_parameters.npz',**{k:f[k] for k in ('genes','components','weights','bins','eligible')})
    for fname in ['query_mix.npz','admitted_train.npz']:
        shutil.copyfile(d/fname,out/fname)
    for path in [project/'scripts/predict_pancrispr_paired_route.py',project/'scripts/predict_pancrispr_landmark.py']:
        shutil.copyfile(path,out/path.name)
    with tarfile.open(d/'paired_worker_python.tar.gz') as worker:
        for member in worker.getmembers():
            if not member.isfile() or Path(member.name).name!=member.name or not member.name.endswith('.py'):raise ValueError('Unexpected worker file')
            (out/member.name).write_bytes(worker.extractfile(member).read())
    shutil.copyfile(project/'docs/pancrispr_paired_route_usage.md',out/'README.md');shutil.copyfile(s/'inputs.npz',out/'example_landmarks.npz')
    lock={'sources':{n:digest(out/n) for n in ('query_mix.npz','admitted_train.npz','route_parameters.npz')},
          'study_forecast_sha256':digest(d/'paired_forecasts.npz'),'held_patients':27,'permitted_controls':47,'historical_patients':985}
    (out/'paired_parameters.json').write_text(json.dumps(lock,indent=2)+'\n')
    archive=s/'paired_library_predictor.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for file in sorted(out.iterdir()):
            if file.is_file():tar.add(file,arcname=file.name)
    verification=s/'replayed_predictions.npz'
    subprocess.run([sys.executable,str(out/'predict_pancrispr_paired_route.py'),str(out),str(out/'example_landmarks.npz'),str(verification)],check=True)
    with np.load(verification) as v,np.load(d/'paired_forecasts.npz') as f:
        np.testing.assert_array_equal(v['ids'],f['ids']);np.testing.assert_array_equal(v['genes'],f['genes']);np.testing.assert_array_equal(v['eligible'],f['eligible'])
        names=f['methods'].tolist();expected=f['forecasts'][[names.index('control_fitted'),names.index('project__both_shifts')]]
        learned,fixed=expected;route=np.where((v['library']=='Avana')[:,None],fixed,learned)
        errors={n:float(np.max(np.abs(v[n]-target))) for n,target in [('fitness',route),('fixed',fixed),('learned',learned)]}
        if max(errors.values())>1e-5:raise ValueError('Saved portable estimator differs from both held components')
    receipt=dict(archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,inference_sha256=digest(verification),source_files=lock,
                 original_forecast_sha256=digest(d/'paired_forecasts.npz'),replayed_screens=54,replayed_genes=12934,maximum_differences=errors)
    (s/'portable_verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);build(p.parse_args().root)
