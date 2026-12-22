"""Contrast current errors with the preceding nominee and preceding best field separately."""
import csv
from html import escape
import math

from scripts.systems_changes1015 import LABELS, ROOT, TEMPLATE, source

CURRENT = '6c473591f827da663925eb369a796bfb9229aac15d53302b6584daa03dcb8cb5'
PRIOR = {'systems_round1011':'070b4c9defaaa10682f57a476edeed13c062d2a191a1ef79bdd480aae9b76119',
         'systems_round1017':'bf6907c2f943e619d0d8f532112dd6b2e12e773610f191542dde45e1f55f89d8'}
MODELS = {'Citrate':(1018,'Profile balancing'),'Growth':(1019,'Dose persistence'),
          'Protein':(1020,'Rank distributions'),'Division':(1021,'Directional motion')}
TITLES = {'previous':'prior nominee','history':'prior field','public':'public benchmarks',
          'full':'full field'}


def previous():
    last = {}
    for filename,pin in PRIOR.items():
        for r in source(filename,pin):
            key = r['task'],r['panel']
            if r['view']=='Full field' and int(r['study'])>int(last.get(key,{}).get('study',0)):
                last[key] = r
    return last


def check(rows):
    prior = previous()
    expected = {(MODELS[task][0],panel,ref) for task,panel in prior for ref in TITLES
                if ref!='public' or task in ('Division','Protein')}
    losses = {}
    for r in rows:
        key = r['study'],r['panel'],r['reference']
        earlier = prior[r['task'],r['panel']]
        if key not in expected:
            raise ValueError(f'Unexpected comparison {key}')
        expected.remove(key)
        last = float(earlier['nominee_error'])
        best = min(last,float(earlier['best_rival_error']))
        if key[2]=='previous' and (r['winner']!=earlier['nominee'] or abs(r['baseline']-last)>1.e-12):
            raise ValueError('Previous nominee changed')
        if key[2]=='history' and abs(r['baseline']-best)>1.e-12:
            raise ValueError('Previous field changed')
        if key[2]=='full' and r['baseline']>best+1.e-12:
            raise ValueError('Previous winner missing from expanded competition')
        if not (all(math.isfinite(r[k]) for k in ('lower','upper','gain','pct','baseline','loss'))
                and 0<r['baseline'] and r['loss']>=0 and r['lower']<=r['upper']
                and abs(losses.setdefault(key[:2],r['loss'])-r['loss'])<1.e-12
                and r['metric']==earlier['error_metric']
                and abs(r['baseline']-r['loss']-r['gain'])<1.e-11
                and abs(100*r['gain']/r['baseline']-r['pct'])<1.e-8):
            raise ValueError(f'Inconsistent errors {key}')
    if expected:
        raise ValueError(f'Missing comparisons {expected}')


def collect():
    prior = previous()
    rows = []
    for r in source('systems_round1018',CURRENT):
        if r['panel_role']!='primary' or r['schedule_role']!='main' or float(r['margin']):
            continue
        task,panel = r['task'],r['panel']
        ref = {'Full field':'full','Public benchmarks':'public','Previous field':'history'}.get(r['view'])
        if r['comparison']==prior[task,panel]['nominee']:
            ref = 'previous'
        if not ref:
            continue
        level = '99375' if task=='Division' and ref=='full' else '975'
        rows.append(dict(study=int(r['study']),task=task,panel=panel,nominee=r['nominee'],reference=ref,
                         winner=r['winner'],metric=r['error_metric'],unit=r['resampling_unit'],
                         loss=float(r['nominee_error']),baseline=float(r['best_rival_error']),
                         gain=float(r['gain']),pct=float(r['gain_percent']),level=float('.'+level),
                         lower=float(r['lower'+level]),upper=float(r['upper'+level]),
                         draws=int(r['draws']),min_omit=r['min_omit'],min_omit_pct=r['min_omit_pct']))
    check(rows)
    return rows


def render(rows):
    by_key = {(r['study'],r['panel'],r['reference']):r for r in rows}
    def cell(r):
        if r is None:
            return '<td class="empty">No public comparison</td>'
        state = 'ahead' if r['lower']>0 else 'behind' if r['upper']<0 else 'uncertain'
        label = dict(ahead='Ahead',behind='Behind',uncertain='Uncertain')[state]
        return (f'<td class="{state}"><strong>{r["pct"]:+.4f}%</strong> {label}'
                f'<small>{escape(r["winner"])}</small>'
                f'<small>Δ {r["gain"]:+.4g} [{r["lower"]:+.4g}, {r["upper"]:+.4g}]</small></td>')
    body,counts = [],[]
    for k,panel in sorted({key[:2] for key in by_key}):
        f = by_key[k,panel,'full']
        body.append(f'<tr data-task="{f["task"]}"><th>{LABELS.get(panel,panel)}'
                    f'<small>{k} · {MODELS[f["task"]][1]}</small><small>{f["loss"]:.6g} {f["metric"]}</small></th>'
                    +''.join(cell(by_key.get((k,panel,j))) for j in TITLES)+'</tr>')
    for key,label in TITLES.items():
        use = [r for r in rows if r['reference']==key]
        counts.append(f'<span><b>{sum(r["lower"]>0 for r in use)} / {len(use)}</b> vs {label}</span>')
    page = TEMPLATE.replace('1011–1015','1018–1021').replace('systems_round1011','systems_round1018')
    page = page.replace('systems_changes1015','systems_changes1021')
    page = page.replace(' The two division models were evaluated on the same recordings.','')
    start = page.index('<th>vs prior')
    end = page.index('</tr></thead>',start)
    page = page[:start]+''.join(f'<th>vs {title}</th>' for title in TITLES.values())+page[end:]
    intro = """The prior nominees come from studies 1011, 1012, 1013 and 1017.
The prior field includes the preceding nominee and all its tested rivals.
The full field also includes this round's controls and mixtures. Some growth alternatives use extra plate information.
"""
    page = page[:page.index('The prior model is')]+intro+page[page.index('Public comparisons include'):]
    return page.replace('COUNTS',''.join(counts)).replace('TABLE_ROWS',''.join(body))


if __name__=='__main__':
    rows = collect()
    with (ROOT/'systems_changes1021.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/'systems_changes1021.html').write_text(render(rows))
