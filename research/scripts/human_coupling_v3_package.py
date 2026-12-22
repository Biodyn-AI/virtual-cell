"""Package the C cell equations and fitted transfer coefficients and test them after extraction."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pandas as pd

from human_coupling_v3 import CHANNELS, digest
from human_coupling_v3_score import MODEL, features, matrix


def package(source,analysis,out):
    repo=Path(__file__).resolve().parents[1];old=json.loads((analysis/'all_forecasts.json').read_text());native=json.loads((analysis/'native.json').read_text());features_all,base=features(native);obs=pd.DataFrame(old['development_outcomes']).set_index(['drug','dose']).value
    fit={}
    for name in (MODEL,'signed_balance'):
        x=matrix(features_all.loc[obs.index],name,base);coef=np.linalg.solve(x.T@x+old['fit'][name]['penalty']*np.eye(x.shape[1]),x.T@obs.to_numpy());fit[name]=coef.tolist()
    fitted=dict(joint_coefficients_ms=fit[MODEL],balance_coefficient_ms=fit['signed_balance'][0],channels=CHANNELS,development_drugs=old['develop_drugs'],development_sha256=digest(analysis/'all_forecasts.json'))
    with tempfile.TemporaryDirectory(dir=analysis) as temporary:
        root=Path(temporary)/'source';root.mkdir()
        for directory,names in ((source/'tworld',['model.c','model.h','metadata.json','LICENSE']),(repo/'scripts',['human_coupling_v3.py','predict_human_coupling_v3.py']),(repo/'src/vhcell',['cardiomyocyte.py'])):
            sub='tworld' if directory.name=='tworld' else 'src/vhcell' if directory.name=='vhcell' else 'scripts';(root/sub).mkdir(parents=True,exist_ok=True)
            for name in names:shutil.copyfile(directory/name,root/sub/name)
        pd.read_csv(source/'newCiPA.csv').query("drug=='verapamil'").to_csv(root/'example_channel_measurements.csv',index=False)
        (root/'fitted.json').write_text(json.dumps(fitted,indent=2)+'\n');shutil.copyfile(repo/'docs/predict_human_coupling_v3.md',root/'README.md')
        with tarfile.open(out,'w:gz') as package:
            for p in sorted(root.rglob('*')):
                if p.is_file():package.add(p,arcname=p.relative_to(root))
        restored=Path(temporary)/'restored';restored.mkdir()
        with tarfile.open(out) as package:package.extractall(restored)
        cmd=[sys.executable,'scripts/predict_human_coupling_v3.py'];subprocess.run(cmd+['compile','.'],cwd=restored,check=True)
        subprocess.run(cmd+['predict','.','example_channel_measurements.csv','verapamil','.001','.01','.1','1','--out','replay.json'],cwd=restored,check=True)
        actual=json.loads((restored/'replay.json').read_text())['predictions'];stored=pd.DataFrame(old['predictions']).query("drug=='verapamil'").sort_values('dose');errors={}
        for k,ref in [('native_apd90_change_ms','native_full'),('predicted_assay_change_ms',MODEL),('signed_balance_assay_change_ms','signed_balance')]:
            error=np.max(abs(np.array([r[k] for r in actual])-stored[ref].to_numpy()));assert error<.002;errors[k]=float(error)
        receipt=dict(model_archive_sha256=digest(out),bytes=out.stat().st_size,restored_four_doses_max_abs_error_ms=errors,source_sha256={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()})
    (analysis/'portable_replay.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','analysis','out'):p.add_argument(k,type=Path)
    a=p.parse_args();package(a.source,a.analysis,a.out)
