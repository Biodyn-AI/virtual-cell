"""Show each primary panel once, using the last nominated forecast in studies 1025–1030."""
import csv
import math
from pathlib import Path
import runpy

from scripts import systems_changes1028 as prior

# A separate reader leaves the older comparison registry and its hashes intact.
reader = runpy.run_path(str(Path(__file__).with_name('systems_round1011.py')))
reader['PINS'].update({
    'citrate_simplex_summary.csv.gz':'9b6f8176875ab602ec8a4275bf543dfca1fb472f20eff0ee668005afbb510a9b',
    'division_inheritance_scores.json':'26b21b617997e5ad6d55a3079dbbc59c997e0ecd41ab87fee4b8ae41957cd3fb',
})


def collect():
    original = prior.collect()
    rows = [r for r in original if r['study'] in (1025,1026)]
    series = {'dispersion1027':'previous','previous':'history','expanded':'full'}
    for r in reader['source']('citrate_simplex_summary.csv.gz'):
        if (r['method']!='sample' or r['draws']!='65536' or r['endpoint']!='TV'
                or float(r['margin']) or r['comparison'] not in series):
            continue
        rows.append(dict(study=1029,task='Citrate',panel=r['site'],nominee='simplex1029',
                         reference=series[r['comparison']],winner=r['winner'],metric='total variation',
                         unit='donor',loss=float(r['loss']),baseline=float(r['rival_loss']),
                         gain=float(r['gain']),pct=float(r['gain_pct']),level=.975,
                         lower=float(r['lower975']),upper=float(r['upper975']),draws=int(r['draws']),
                         min_omit=float(r['min_omit']),min_omit_pct=''))
    panels = reader['source']('division_inheritance_scores.json')['panels']
    for site in ('Clemson20','Granada'):
        sample = panels[site]['all']
        for key,ref in [('paths_joint','previous'),('history1028','history'),('public','public'),('full','full')]:
            score = sample['comparisons'][key]
            level = '99375' if ref=='full' else '975'
            lo,hi = score['absolute'][level]
            rows.append(dict(study=1030,task='Division',panel=site,nominee='inheritance_joint',
                             reference=ref,winner=score['winner'],metric='Brier',unit='recording',
                             loss=sample['nominee'],baseline=score['brier'],gain=score['gain'],
                             pct=score['pct'],level=float('.'+level),lower=lo,upper=hi,
                             draws=sample['draws'],min_omit=score['omission'][0],min_omit_pct=''))
    check(rows)
    return rows


def check(rows):
    key = lambda r:(r['task'],r['panel'],r['reference'])
    old = {key(r):r for r in prior.collect()}
    if len(rows)!=len(old) or set(map(key,rows))!=set(old):
        raise ValueError('Missing or duplicated panel contrast')
    errors = {}
    for r in rows:
        k = key(r)
        if r['study'] in (1025,1026):
            if r!=old[k]:
                raise ValueError('Earlier comparison changed')
            continue
        before = old[k[:2]+('full',)]
        a,b = r['loss'],r['baseline']
        if (not all(math.isfinite(r[n]) for n in ('loss','baseline','gain','pct','lower','upper'))
                or r['lower']>r['upper'] or b<=0 or a<0 or abs(errors.setdefault(k[:2],a)-a)>1e-12
                or abs(b-a-r['gain'])>1e-12 or abs(100*(1-a/b)-r['pct'])>1e-8
                or k[2]=='previous' and (r['winner']!=before['nominee'] or abs(b-before['loss'])>1e-12)
                or k[2]=='history' and abs(b-before['baseline'])>1e-12
                or k[2]=='full' and b>before['baseline']+1e-12):
            raise ValueError(f'Inconsistent follow-up for {k}')


def render(rows):
    return (prior.render(rows).replace('1025–1028','1025–1030')
            .replace('systems_changes1028.csv','systems_changes1030.csv')
            .replace('All comparisons</a>','Earlier comparisons</a>')
            .replace('Composition dispersion','Citrate ratios')
            .replace('Trajectory order','Maternal history')
            .replace('1018, 1019, 1020 and 1021','1020 for protein, 1019 for growth, 1027 for citrate and 1028 for division')
            .replace('The full field also', 'The full citrate comparison includes mixtures using the candidate. The full field also')
            .replace('Each count shows', 'Each panel appears once with its latest candidate. Each count shows'))


if __name__=='__main__':
    rows = collect()
    with (prior.ROOT/'systems_changes1030.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (prior.ROOT/'systems_changes1030.html').write_text(render(rows))

