"""Export historical calibration, numerical kernels, and source-model specifications for the Sanger joint predictor."""
import argparse
import csv
import inspect
import json
from pathlib import Path
import re
import shutil
import tarfile
import zipfile
import numpy as np
import pandas as pd
from fresh_organoid_sanger_score import digest
from organoid_trplet_score import axis_map
from pancrispr_independent_refit import fit_one,seed,gene_hash,PARAMS
from pancrispr_landmark import component_forecasts,standardize,sparse_ridge,severity
from pancrispr_landmark_score import output_fit
from pancrispr_glioma_pilot_models import quantile_transfer
from pancrispr_sanger_kernel import predict_kernels,kernel_inputs,squared_distance


def build(root):
    repo=Path(__file__).resolve().parents[1];old=root/'analyses/2026-12-05-fresh-sanger-ky';bank=root/'analyses/2026-12-05-fresh-sanger-joint-kernel';dest=bank/'portable';dest.mkdir(exist_ok=True)
    authors=root/'source-archives/2026-12-05-pancrispr-landmark';archive=authors/'ceres-infer.zip';learnt=bank/'ky_native.npz'
    if digest(learnt)!=json.loads((bank/'ky_native_seal.json').read_text())['forecast_sha256']:raise ValueError('Released mixture weights changed')
    with np.load(learnt) as mix,np.load(old/'inputs.npz') as inputs,np.load(old/'forest_axis.npz') as a,np.load(old/'native_bank.npz') as n,np.load(old/'refit.npz') as r:
        genes=mix['genes'];pilot=a['pilot'];x=inputs['train_x'][:,axis_map(inputs['pilot'],pilot)];y=inputs['train_y'][:,axis_map(inputs['genes'],genes)];ni=axis_map(n['genes'],genes);ri=axis_map(r['genes'],genes);ai=axis_map(a['genes'],genes)
        parms=dict(genes=genes,pilot=pilot,x=x,y=y,features=a['features'][ai],entrez=a['entrez'][ai],trees=n['trees'][ni],weights=mix['quartile_weights'],bins=mix['bins'],components=mix['components'])
        # Only historical rows enter both output calibrations. Receiving forest outputs are absent from this package.
        for name,est in [('goloco',n['pred'][len(x):2*len(x),ni]),('local_refit',r['oof'][:,ri])]:
            for k,value in output_fit(est,y).items():parms[name+'_'+k]=value
    with (authors/'L200_landmark_genes.csv').open() as stream:
        ident={r['feature'].split(' (')[0]:re.search(r'\((\d+)\)',r['feature'])[1] for r in csv.DictReader(stream)}
    file=authors/'19q4_Achilles_gene_effect.csv';cols=pd.read_csv(file,nrows=0).columns;by_id={m[1]:k for k in cols if (m:=re.search(r'\((\d+)\)$',k))};columns=[by_id[ident[g]] for g in pilot]
    parms['reference']=pd.read_csv(file,usecols=columns)[columns].to_numpy()
    with zipfile.ZipFile(archive) as source:
        members=[source.getinfo('ceres-infer/L200_models/model_rd10_'+g+'.pkl') for g in genes]
        parms['archive_crc']=np.array([m.CRC for m in members],dtype='u4');parms['archive_size']=np.array([m.file_size for m in members])
    np.savez_compressed(dest/'parameters.npz',**parms);(dest/'pilot.tsv').write_text('gene_symbol\n'+'\n'.join(pilot)+'\n');(dest/'targets.tsv').write_text('gene_symbol\n'+'\n'.join(genes)+'\n')
    kernels=[sparse_ridge,standardize,severity,component_forecasts,quantile_transfer,squared_distance,kernel_inputs,predict_kernels]
    (dest/'sanger_joint_kernels.py').write_text('import numpy as np\n\n'+'\n\n'.join(inspect.getsource(f) for f in kernels))
    (dest/'sanger_refit.py').write_text('import numpy as np\nimport hashlib\nfrom sklearn.ensemble import RandomForestRegressor\n\nPARAMS='+repr(PARAMS)+'\n\n'+'\n\n'.join(inspect.getsource(f) for f in (gene_hash,seed,fit_one)))
    for path,name in [(repo/'scripts/fresh_organoid_sanger_joint_predict.py','predict.py'),(repo/'scripts/fresh_organoid_sanger_predict.py','fresh_organoid_sanger_predict.py'),(repo/'scripts/pancrispr_forest_reader.py','pancrispr_forest_reader.py'),(repo/'docs/fresh_organoid_sanger_joint_predict.md','README.md'),(old/'portable/example_landmarks.tsv','example_landmarks.tsv')]:shutil.copyfile(path,dest/name)
    (dest/'requirements.txt').write_text('numpy==2.4.6\nscikit-learn==1.9.1\nnumba==0.68.1\nthreadpoolctl>=3\n')
    names=['predict.py','sanger_refit.py','fresh_organoid_sanger_predict.py','pancrispr_forest_reader.py','sanger_joint_kernels.py','parameters.npz','pilot.tsv','targets.tsv','example_landmarks.tsv','README.md','requirements.txt'];package=dest/'sanger_joint_kernel_predictor.tar.gz'
    with tarfile.open(package,'w:gz') as f:
        for n in names:f.add(dest/n,arcname=n)
    report={'inputs':'146 historical Sanger profiles, 689 historical Broad pilot profiles, fixed target coefficients and forest specifications','parameters_sha256':digest(dest/'parameters.npz'),'archive_bytes':package.stat().st_size,'archive_sha256':digest(package),'upstream_zenodo':'10.5281/zenodo.14251390','upstream_bytes':archive.stat().st_size,'upstream_md5':'3811e49729e22d3146d2d57c04f0834c','members':{n:digest(dest/n) for n in names},'numerical_forecast':digest(learnt)}
    (dest/'package.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();build(args.root)
