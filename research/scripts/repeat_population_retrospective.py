"""Recompare the unchanged population column in two released, nested antibody score tables."""
import csv
import gzip
from hashlib import file_digest,sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_data import BACKBONE, TARGETS
from scripts.repeat_surface_score import GRID, envelope
from scripts.repeat_surface_summary import lines


NOMINEE = 'population'
SIZES = {'reserve':{'Newcastle':54,'MGB':92},'acquisition':{'Chongqing':40,'HCC':15,'HCC_all':23}}


def verify(folder,stem):
    receipt = json.loads((folder/f'repeat_{stem}_recovery.json').read_bytes())['outputs_sha256']
    hashes = {}
    for suffix in ('json.gz','csv'):
        path = folder/f'repeat_{stem}_scores.{suffix}'
        key = 'results/'+path.name
        with path.open('rb') as stream:
            hashes[key] = file_digest(stream,'sha256').hexdigest()
        if hashes[key]!=receipt[key]:
            raise ValueError(f'Changed score file {key}')
    return hashes


def read(folder,stem,protocol,nominee):
    with gzip.open(folder/f'repeat_{stem}_scores.json.gz','rb') as stream:
        report = json.load(stream)
    if (report['protocol']!=protocol or report['nominee']!=nominee or report['grid']!=GRID.tolist()
            or report['markers']!=list(TARGETS) or report['sites'].keys()!=SIZES[stem].keys()):
        raise ValueError('Different score panel or protocol')
    sites = {}
    names = next(iter(report['sites'].values()))['methods']
    for site,n in SIZES[stem].items():
        study = report['sites'].pop(site)
        donors,loss = study['donors'],np.asarray(study['scores'])
        if (names!=study['methods'] or donors!=sorted(set(donors)) or len(donors)!=n
                or loss.shape!=(n,len(names)) or not np.isfinite(loss).all() or loss.min()<=0):
            raise ValueError(f'Unexpected scores or roster at {site}')
        np.testing.assert_array_equal(np.asarray(study['marker_scores']).mean(1),loss)
        sites[site] = donors,loss
    return names,sites,report['coefficients_sha256']


def overlap(trial,all_hcc):
    donors,loss = trial
    full,all_loss = all_hcc
    if not set(donors)<set(full) or not np.array_equal(loss,all_loss[[full.index(k) for k in donors]]):
        raise ValueError('UCSF trial is not an exact subset of all UCSF scores')


def pairs(singles):
    return [a+'+'+b for a,b in combinations(singles,2)]


def fields(old,later):
    """Align the original order by full labels, including the 4,655 historical weights."""
    rivals = old[:119]
    uk = ['uk:'+key for key in pairs(old[:97]) if key!='compact_0.001+depth_corrected']
    public = old[:38]+['cytovi']
    if (len(uk)!=4655 or old[33:38]!=['tabdpt','tabicl','kumo','transfer_tabdpt','transfer_tabicl']
            or old[96]!='cytovi' or len(set(old))!=11796 or old!=rivals+pairs(rivals)+uk+[NOMINEE]
            or later[:120]!=rivals+[NOMINEE] or len(set(later))!=14109
            or later!=later[:137]+pairs(later[:137])+uk+['antibody']):
        raise ValueError('Unexpected method or historical mixture order')
    return dict(original=old,conventional=public+pairs(public)+[NOMINEE],
                complete=[key for key in later if key!=NOMINEE]+[NOMINEE])


def select(loss,labels,requested):
    positions = {key:i for i,key in enumerate(labels)}
    return loss[:,[positions[key] for key in requested]]


def evaluate(loss,names,draws=65536):
    if names[-1]!=NOMINEE or loss.shape[1]!=len(names):
        raise ValueError('Expected the population score in the last column')
    stats = envelope(loss,names,len(names)-1,draws,seed=211,two_sites=True,alpha=.05/(211*212))
    stats['improved'] = int((np.array(stats.pop('donor_gains_vs_point_rival'))>0).sum())
    return stats


def audit(folder):
    verified = {k:v for stem in SIZES for k,v in verify(folder,stem).items()}
    old,previous,coef = read(folder,'reserve',211,NOMINEE)
    later,current,other = read(folder,'acquisition',212,'antibody')
    if coef!=other:
        raise ValueError('Changed historical coefficients')
    overlap(current['HCC'],current['HCC_all'])
    groups = fields(old,later)
    panel = dict(inputs=BACKBONE,targets=TARGETS,grid=GRID.tolist(),
                 original_singles=old[:119]+[NOMINEE],added_singles=later[120:137]+['antibody'],
                 conventional_singles=groups['conventional'][:39],coefficients_sha256=coef,
                 order_sha256={k:sha256(('\n'.join(v)+'\n').encode()).hexdigest() for k,v in groups.items()})
    results,rows = {},[]
    for site,(donors,loss) in {**previous,**current}.items():
        role = ('original' if site in previous else
                'overlapping sensitivity' if site=='HCC_all' else 'retrospective')
        labels = old if site in previous else later
        results[site] = dict(role=role,comparisons={})
        for name,requested in groups.items():
            if site in previous and name=='complete':
                continue
            stats = evaluate(select(loss,labels,requested),requested)
            results[site]['comparisons'][name] = stats
            row = lines(site,NOMINEE,name,stats)
            rows.append(dict(role=role,seed=211,donors_favoring_nominee=stats['improved'],**row))
            print(site,name,stats['winner'],stats['rank'],stats['percent'],flush=True)
    # Check every original interval and sensitivity against the released summary.
    with (folder/'repeat_reserve_scores.csv').open() as stream:
        saved = {(r['site'],r['endpoint']):r for r in csv.DictReader(stream)}
    for row in rows:
        if row['role']=='original':
            expected = saved[row['site'],'primary' if row['endpoint']=='original' else 'conventional']
            if expected['winner']!=row['winner']:
                raise ValueError('Different historical winner')
            for k,v in row.items():
                if k in expected and type(v) in (float,int):
                    np.testing.assert_allclose(v,float(expected[k]),rtol=0,atol=1.e-10)
    return dict(retrospective=True,nominee=NOMINEE,verified=verified,panel=panel,sites=results),rows


def save(folder):
    report,rows = audit(folder)
    path = folder/'repeat_population_retrospective.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with path.with_suffix('.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    save(Path('results'))
