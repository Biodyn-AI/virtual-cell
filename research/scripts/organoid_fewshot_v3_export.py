"""Package site-specific, source-only four-donor calibration reference arrays and example inputs."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import numpy as np
import pandas as pd

from organoid_fewshot_v3 import STUDY, BRIDGE, read_inputs
from organoid_fitness_score import patient_means
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def runtime_files(folder):
    # Copy the exact pure definitions used by prediction. The research modules
    # also import literature comparison and outcome readers outside this API.
    source=Path(__file__).resolve().parent
    definitions={
        'organoid_assay_bridge': ('from organoid_recipient_calibration import kernels, local_ridge', ['ridge']),
        'organoid_recipient_calibration': ('import numpy as np', ['kernels','local_ridge']),
        'organoid_fewshot_v3': ('import numpy as np\nimport hashlib', ['shrink_offset','_cross_gene_offset']),
        'organoid_fewshot_v3_refine': ('import numpy as np\nfrom organoid_fewshot_v3 import _cross_gene_offset', ['choose_weights','group_fit']),
        'organoid_trplet_score': ('import numpy as np\nimport pandas as pd', ['axis_map']),
        'predict_organoid_nomination_v2': ('import numpy as np', ['read_query'])}
    files=[source/'predict_organoid_fewshot_v3.py']
    for module,(header,needed) in definitions.items():
        body=(source/(module+'.py')).read_text();nodes={n.name:n for n in ast.parse(body).body if isinstance(n,ast.FunctionDef)}
        lines=[ast.get_source_segment(body,nodes[name]) for name in needed]
        dest=folder/(module+'.py');dest.write_text(header+'\n\n\n'+'\n\n\n'.join(lines)+'\n');files.append(dest)
    return files


def release(root):
    a=root/'analyses';study=a/STUDY;dest=study/'portable'; dest.mkdir(exist_ok=True)
    axes,targets,cohorts,outcomes=read_inputs(root); controls=a/'2026-11-30-fitness-transfer/inputs.npz';prior=a/'2026-11-30-organoid-assay/priors.npz';matched=pd.read_csv(a/BRIDGE/'paired_cells.csv')
    with np.load(controls) as c,np.load(prior) as z,np.load(root/'source-archives/2026-12-05-broad-nextgen-index/control_433_gene_mean.npz') as ctl:
        pct=ctl['mean'];pct_genes=ctl['symbol'];cc=c['genes'];pg=z['genes'];ib=axis_map(z['line_ids'],matched.BROAD_ID);isg=axis_map(c['cells'],matched.cell)
        valid=np.isin(cc,axes);refs={'broad':(pg,z['lx'][ib],pg,z['ly'][ib]),'sanger':(cc[valid],c['expr'][isg][:,valid]/np.log(2),cc,c['paired'][isg])}
    records={}
    for site,other,test,train,other_train in [('broad','sanger','adherent','btrain','strain'),('sanger','broad','sanger','strain','btrain')]:
        with np.load(study/(test+'.npz')) as b:
            genes=b['genes'];blocks=b['blocks'];unit=b['ids'];m=b['methods'].tolist();base=b['bases'][list(b['base_kinds']).index('ensemble')]
            prior_offset=b['offsets'][m.index('four_empirical_bayes')]
        with np.load(a/BRIDGE/(site+'.npz')) as b:
            g=axis_map(b['genes'],genes); f={k:b[k][g] for k in ('target','slope','source')}
        cellaxis,cx,cellgenes,cy=refs[site];cy=cy[:,axis_map(cellgenes,genes)];g=axis_map(targets,genes);oux,oy=outcomes[other];oy=oy[:,g]
        org_x=patient_means(cohorts[other_train][3],cohorts[other_train][1],oux);om=np.nanmedian(oy,0)
        features=np.column_stack((f['target'],f['target']+f['slope']*(om-f['source']),om,f['source'],np.std(cy,0),np.nanstd(oy,0)))
        reference=dest/(site+'_reference.npz');np.savez_compressed(reference,genes=genes,rna=axes,org_x=org_x,org_y=oy,cell_x=cx,cell_y=cy,cell_rna=axis_map(axes,cellaxis),features=features,local_anchor=pct[axis_map(pct_genes,genes)] if site=='broad' else f['target'],**f)
        # Use four single-culture calibration donors and a single-culture recipient so
        # that sample-to-patient aggregation cannot change the benchmark replay.
        tr=cohorts[train];ntr=np.array([np.sum(tr[1]==p)==1 for p in tr[1]]);te=cohorts[test];nte=np.array([np.sum(te[1]==p)==1 for p in te[1]])
        ix=next(i for i,bl in enumerate(blocks) if all(u in tr[1][ntr] for u in bl)); bl=blocks[ix];lookup={v:i for i,v in enumerate(tr[1])};rows=[lookup[u] for u in bl]
        donor=te[1][np.flatnonzero(nte)[0]];ti=np.flatnonzero(te[1]==donor)[0];un,y=outcomes[site]
        calibration=dest/(site+'_example_calibration.npz');qp=dest/(site+'_example_query.npz');np.savez_compressed(calibration,ids=bl,rna=axes,tpm=np.exp2(tr[3][rows].astype(float))-1,genes=genes,fitness=y[np.ix_(axis_map(un,bl),g)])
        np.savez_compressed(qp,ids=[donor],rna=axes,tpm=np.exp2(te[3][[ti]].astype(float))-1)
        records[site]=dict(block=ix,donor=str(donor));refined=study/'refinement'/(test+'.npz')
        with np.load(refined) as b:rexp=b['static'][ix]+b['weights'][ix,1]*b['deviation'][ix,list(unit).index(donor)]
        records[site]['expected']=(base[list(unit).index(donor)]+prior_offset[ix],rexp)
    runtime=dest/'runtime';runtime.mkdir(exist_ok=True)
    path=dest/'four_donor_organoid_predictor.tar.gz';codes=runtime_files(runtime)
    with tarfile.open(path,'w:gz',compresslevel=2) as tar:
        for p in sorted(dest.glob('*.npz')):tar.add(p,arcname=p.name)
        for p in codes:tar.add(p,arcname='scripts/'+p.name)
        tar.add(Path(__file__).resolve().parents[1]/'docs/organoid_fewshot_v3_results.md',arcname='README.md')
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        w=Path(tmp)
        with tarfile.open(path) as tar:tar.extractall(w)
        for site,record in records.items():
            args=[site+'_reference.npz',site+'_example_calibration.npz',site+'_example_query.npz',site+'.npz']
            subprocess.run([sys.executable,'scripts/predict_organoid_fewshot_v3.py',*args],cwd=w,check=True)
            with np.load(w/(site+'.npz')) as z:
                delta=[]
                for name,expected in zip(('individual','refined'),record.pop('expected')):
                    np.testing.assert_allclose(z[name][0],expected,atol=5e-6,rtol=0);delta.append(float(abs(z[name][0]-expected).max()))
                record.update(genes=len(z['genes']),max_abs_registered_error=delta[0],max_abs_refined_error=delta[1])
    (dest/'verification.json').write_text(json.dumps(dict(archive=path.name,bytes=path.stat().st_size,sha256=digest(path),replays=records,source_files=len(codes)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);release(p.parse_args().root)
