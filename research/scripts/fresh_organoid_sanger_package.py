"""Package the frozen Sanger estimator and verify standalone predictions from independent input orderings."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pandas as pd

from fresh_organoid_sanger_score import digest
from organoid_trplet_score import axis_map


def write_query(path, ids, genes, values):
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n'); writer.writerow(['sample_id',*genes]);writer.writerows([i,*[format(float(v),'.17g') for v in sample]] for i,sample in zip(ids,values))


def package(study):
    home=Path(__file__).resolve().parents[1]; portable=study/'portable'
    with np.load(portable/'parameters.npz') as params,np.load(study/'inputs.npz') as received,np.load(study/'forecast_wide.npz') as bank:
        genes=params['genes'];pilot=params['pilot'];ids=received['ids'];x=received['query'][:,axis_map(received['pilot'],pilot)]
        np.testing.assert_array_equal(bank['ids'],ids);np.testing.assert_array_equal(bank['genes'],genes)
        expected=bank['values'][list(bank['methods']).index('local_quartiles')]
    seal=json.loads((study/'forecast_seal.json').read_text())
    if digest(study/'forecast_wide.npz')!=seal['files']['forecast_wide.npz']:raise ValueError('Frozen comparison bank changed')
    shutil.copyfile(home/'scripts/fresh_organoid_sanger_predict.py',portable/'predict.py')
    shutil.copyfile(home/'docs/fresh_organoid_sanger_predict.md',portable/'README.md')
    write_query(portable/'example_landmarks.tsv',ids[:1],pilot,x[:1]);(portable/'pilot.tsv').write_text('gene_symbol\n'+'\n'.join(pilot)+'\n')
    files=['predict.py','sanger_kernels.py','parameters.npz','pilot.tsv','example_landmarks.tsv','README.md']
    archive=portable/'sanger_landmark_predictor.tar.gz'
    with tarfile.open(archive,'w:gz') as f:
        for name in files:f.add(portable/name,arcname=name)
    results={};env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(dir=portable) as temp:
        directory=Path(temp)
        with tarfile.open(archive) as f:f.extractall(directory)
        for name in files:
            if digest(directory/name)!=digest(portable/name):raise ValueError('Changed packaged member')
        for key,row,col in [('all',np.arange(len(ids)),np.arange(len(pilot))),('reversed',np.arange(len(ids))[::-1],np.arange(len(pilot))[::-1]),('single',np.array([0]),np.arange(len(pilot)))]:
            write_query(directory/'query.tsv',ids[row],pilot[col],x[np.ix_(row,col)])
            subprocess.run([sys.executable,'predict.py','query.tsv','out.tsv'],cwd=directory,env=env,check=True)
            observed=pd.read_csv(directory/'out.tsv',sep='\t',index_col=0)
            np.testing.assert_equal(observed.columns.to_numpy(),ids[row]);np.testing.assert_equal(observed.index.to_numpy(),genes)
            fresh=observed.to_numpy(dtype='f4').T;error=abs(fresh-expected[row]);worst=float(error.max())
            if worst>2e-6:raise ValueError('Standalone output differs from fixed bank: '+str(worst))
            results[key]={'patients':len(row),'checked_predictions':error.size,'bitwise_equal':int(np.count_nonzero(error==0)),'maximum_absolute_error':worst}
    receipt={'model':'Sanger-only local quartile mixture','historical_patients':146,'genes':len(genes),'landmarks':len(pilot),
             'source_seal':digest(study/'forecast_seal.json'),'parameters':digest(portable/'parameters.npz'),
             'archive_sha256':digest(archive),'archive_bytes':archive.stat().st_size,'members':{k:digest(portable/k) for k in files},'replay':results}
    (portable/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(results),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study',type=Path);args=parser.parse_args();package(args.study)
