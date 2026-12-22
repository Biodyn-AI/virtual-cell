"""Bundle the fixed adherent predictor, then restore and verify every file on disk."""
import argparse
import ast
import gzip
import io
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
from organoid_trplet import digest
from predict_organoid_adherent import STUDY,FIT,SOURCE


def package(root,repo):
    study=root/'analyses'/STUDY
    files={}
    pending=['predict_organoid_adherent','verify_organoid_adherent_portable']
    while pending:
        mod=pending.pop();key='scripts/'+mod+'.py'
        if key in files:continue
        p=repo/key;files[key]=p
        for node in ast.walk(ast.parse(p.read_text())):
            deps=[n.name.split('.')[0] for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) else []
            pending.extend(n for n in deps if n and (repo/'scripts'/(n+'.py')).exists())
    for name in ['predict_organoid_adherent','organoid_adherent_transfer_plan','organoid_adherent_isozyme_plan','organoid_adherent_transfer_results']:
        files['docs/'+name+'.md']=repo/'docs'/(name+'.md')
    for rel in ['2026-11-30-organoid-assay/priors.npz','2026-12-05-organoid-deviations/seal.json',
                FIT+'/portable_model.npz',FIT+'/portable_model.json',STUDY+'/portable_parameters.npz',
                STUDY+'/portable_parameters.json',SOURCE+'/human2.xml']:
        files['analyses/'+rel]=root/'analyses'/rel
    with np.load(study/'query.npz') as b:
        np.savez_compressed(study/'portable_example_query.npz',genes=b['genes'],ids=b['ids'][:1],tpm=b['tpm'][:1],tissues=b['tissues'][:1])
    files['example_query.npz']=study/'portable_example_query.npz'
    readme=study/'standalone_readme.md'
    readme.write_text((repo/'docs/predict_organoid_adherent.md').read_text().replace('](organoid_','](docs/organoid_').replace('](../scripts/','](scripts/'))
    files['README.md']=readme
    hashes={n:digest(p) for n,p in files.items()}
    archive=study/'adherent_predictor.tar.gz';staged=archive.with_suffix('.partial')
    with staged.open('wb') as out,gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0,compresslevel=2) as gz,tarfile.open(fileobj=gz,mode='w') as bundle:
        for name,path in sorted(files.items()):bundle.add(path,name,recursive=False)
        manifest=(json.dumps(hashes,sort_keys=True,indent=2)+'\n').encode()
        info=tarfile.TarInfo('MANIFEST.json');info.size=len(manifest);bundle.addfile(info,io.BytesIO(manifest))
    staged.replace(archive)
    restore=study/'standalone_predictor_replay'
    restore.mkdir(exist_ok=True)
    with tarfile.open(archive) as source:source.extractall(restore)
    if any(digest(restore/name)!=sha for name,sha in hashes.items()):raise ValueError('Restored file hash mismatch')
    info=dict(archive=archive.name,archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,
              restored_inputs=hashes,source_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip())
    (study/'standalone_release.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);args=a.parse_args()
    package(args.root,Path(__file__).resolve().parents[1])
