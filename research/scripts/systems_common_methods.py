"""958. Descriptive best possible worst-site gap for one fixed historical method name."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PLAN = '3c80ee96adde571e699a64d1c5d53d20b7c8643239ebbeb2b92b087324eb3dde'
DIVISION = 'b083b1de47ae9a95c2fc7e519883038eeecbee05d08ecfd5b98c9d9c98d1a028'
CITRATE = '5da012b634591cea704136ed36999cc88819420a8030a4557d83f34b452bc683'
GROWTH = '69d7708f885992fc8a2c9afa20351af7ae635f389cc3eb6568a20210f17d20ee'
PROTEIN = 'a2933577c424c119dd2dae35bada8f1c641f49ddf9bce2e31bd3d6615ce6c29d'
TABLES = {
    'Michigan':'b7ce9231728c0520db8bd5e4fbc8c621a0c9a624ffd1d64b2f9dc9b395aae1f4',
    'Texas':'cf9af26caa28e954cca3c50c4b30dc4b2f11300f088a14702fbe68f5dc2c918e',
    'Kidney':'cfc2748b4eae0826054afd20e9f602f01ed53dc19ba537fbdf4e16f4aed09133'}


def audit(errors,nominee):
    if (not errors.index.is_unique or not errors.columns.is_unique or nominee not in errors.index
            or errors.loc[nominee].isna().any() or np.isinf(errors.values).any() or
            (errors.values<=0).any()):
        raise ValueError('Inconsistent method coverage or losses')
    # A missing method can set a site's minimum but cannot be chosen across sites.
    best = errors.min()
    leaders = [min(errors.index[errors[k]==best[k]]) for k in errors]
    gaps = 100.*(errors/best-1.)
    worst = gaps.max(axis=1,skipna=False).dropna()
    choice = min(worst.index[worst==worst.min()])
    selected = sorted(set(leaders+[choice,nominee]))
    excess = {k:[None if pd.isna(x) else float(x) for x in gaps.loc[k]] for k in selected}
    return dict(sites=list(errors),counts=errors.count().tolist(),minimum=best.tolist(),leaders=leaders,
                common=len(worst),within={str(x):int((worst<=x).sum()) for x in (.1,.5,1,2)},
                winners=int((worst<=1.e-8).sum()),choice=choice,nominee=nominee,excess=excess)


def digest(path):
    if path.is_symlink():
        raise ValueError(path)
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked(path,pin):
    if digest(path)!=pin:
        raise ValueError('Digest mismatch '+str(path))
    return path


def series(folder,task,names,scores):
    rows = {}
    for key in names:
        filename = key+('_all.npz' if task=='division' else '.npz')
        with np.load(checked(folder/filename,scores['files'][filename])) as f:
            if task=='division':
                values = np.r_[f['loss'].mean(0),f['candidate'].mean()]
                ids = f['labels'].tolist()+['surprise_state']
            else:
                values,ids = f['mae'],f['names'].tolist()
        rows[key] = pd.Series(values,index=ids)
    return pd.DataFrame(rows)


def citrate(base):
    def read(path,pin):
        return pd.read_csv(checked(path,pin),usecols=['method','site','loss'],
                           float_precision='round_trip',keep_default_na=False)
    folder = base/'2026-12-19-systems-citrate-generator/scores'
    latest = json.loads(checked(folder/'assessment.json',CITRATE).read_bytes())
    pieces = [read(folder/'points.csv.gz',latest['points_sha256'])]
    pin = latest['prior']
    for name in ('channels','anchor','transport','context','distribution','reference_test',
                 'pools_test','tangent_test','subsets','auxiliary_test','joint_test'):
        stem = 'systems_citrate_'+name
        record = json.loads(checked(ROOT/'results'/(stem+'_assessment.json'),pin).read_bytes())
        pieces.append(read(ROOT/'results'/(stem+'_points.csv.gz'),record['points_sha256']))
        pin = record['prior']
    columns = {}
    for site,pin in TABLES.items():
        previous = read(base/'2026-12-18-citrate-common'/(site+'_points.csv.gz'),pin)
        frames = [previous]+[p[p.site==site] for p in pieces]
        col = pd.concat(frames,ignore_index=True)
        if not (col.site==site).all() or len(col)!=latest['panels'][site]['expanded']+1:
            raise ValueError('Incomplete citrate field')
        columns[site] = col.set_index('method',verify_integrity=True).loss
    return pd.DataFrame(columns)


def report(base):
    checked(ROOT/'docs/systems_common_methods_plan.md',PLAN)
    div = base/'2026-12-19-systems-division-surprise/assessment'
    growth = base/'2026-12-19-systems-growth-covariance/scores'
    protein = base/'2026-12-19-systems-cd4-balance/scores'
    scores = json.loads(checked(div/'scores.json',DIVISION).read_bytes())
    values = series(div,'division',['Clemson20','Granada','Clemson10'],scores)
    rows = dict(division=audit(values.iloc[:,:2],'surprise_state'),division_all=audit(values,'surprise_state'))
    scores = json.loads(checked(growth/'summary.json',GROWTH).read_bytes())
    for key,suffix in [('growth',['date']),('growth_subsets',['single','multiple'])]:
        labels = [site+'_'+k for k in suffix for site in ('FF','FG')]
        rows[key] = audit(series(growth,'growth',labels,scores),'covariance956')
    with gzip.open(checked(protein/'comparisons.json.gz',PROTEIN)) as f:
        scores = json.load(f)
    names = ['Stanford','Berlin','Miami','Melbourne','CAVA','Immuno']
    values = pd.DataFrame({s:np.load(checked(protein/(s+'.npy'),scores['files'][s])).mean(0)
                           for s in names},index=scores['labels'])
    for j in range(3):
        rows['cd4_'+str(j)] = audit(values.iloc[:,2*j:2*j+2],'balance957')
    rows['cd4_all'] = audit(values,'balance957')
    values = citrate(base)
    rows['lung'] = audit(values[['Michigan','Texas']],'generator955')
    rows['kidney'] = audit(values[['Michigan','Kidney']],'generator955')
    rows['citrate_all'] = audit(values,'generator955')
    return dict(study=958,plan=PLAN,program=digest(Path(__file__)),panels=rows,
                inputs=[DIVISION,CITRATE,GROWTH,PROTEIN],descriptive_only=True)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    summary = report(folder.parent)
    path = folder/'summary.json'
    with path.open('x') as out:
        print(json.dumps(summary,indent=2,allow_nan=False),file=out)
    print(digest(path))
