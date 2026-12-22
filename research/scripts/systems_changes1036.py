"""Show the latest candidate per primary panel, including matched and expanded fields."""
import csv
from html import escape
import math
from scripts import systems_changes1030 as previous
from scripts import systems_round1031 as current
from scripts.systems_changes1015 import LABELS, ROOT, TEMPLATE

MODELS = {'Protein':(1031,'Marker contributions'),'Growth':(1033,'Conditional growth'),
          'Citrate':(1032,'Linked carbon counts'),'Division':(1036,'Direction of change')}
TITLES = {'previous':'prior nominee','history':'prior field','public':'public benchmarks',
          'matched':'matched inputs','full':'full field'}
MATCHED = {'Protein':'full','Division':'full','Growth':'matched','Citrate':'field'}


def main(entry):
    return entry['panel_role']=='primary' and entry['schedule_role']=='main' and entry['margin']==0


def latest():
    return (r for r in current.comparisons() if main(r) and r['study']==MODELS[r['task']][0])


def predecessors():
    prior = {(r['task'],r['panel']):r for r in previous.collect() if r['reference']=='full'}
    for r in current.division():
        if r['study']==1035 and r['view']=='Full field':
            prior['Division',r['panel']] = dict(nominee=r['nominee'],metric=r['error_metric'],
                                                baseline=r['best_rival_error'],loss=r['nominee_error'])
    return prior


def check(rows):
    before = predecessors()
    expected = {(task,panel,ref) for task,panel in before for ref in TITLES
                if ref!='public' or task in ('Protein','Division')}
    losses = {}
    for r in rows:
        k = (r['task'],r['panel'],r['reference'])
        if k not in expected:
            raise ValueError(f'Unexpected comparison {k}')
        expected.remove(k)
        old = before[k[:2]]
        a,b = r['loss'],r['baseline']
        best = min(old['loss'],old['baseline'])
        if (not all(math.isfinite(r[n]) for n in ('loss','baseline','gain','pct','lower','upper'))
                or r['study']!=MODELS[k[0]][0] or r['metric']!=old['metric']
                or r['level']!=(.99375 if k[0]=='Division' and k[2] in ('full','matched') else .975)
                or r['lower']>r['upper'] or b<=0 or a<0 or abs(losses.setdefault(k[:2],a)-a)>1.e-12
                or abs(b-a-r['gain'])>1.e-12 or abs(100*(1-a/b)-r['pct'])>1.e-8
                or k[2]=='previous' and (r['winner']!=old['nominee'] or abs(b-old['loss'])>1.e-12)
                or k[2]=='history' and abs(b-best)>1.e-12
                or k[2]=='full' and b>best+1.e-12):
            raise ValueError(f'Inconsistent follow-up for {k}')
    if expected:
        raise ValueError(f'Missing comparisons {expected}')


def collect():
    before = predecessors()
    rows = []
    for r in latest():
        task,panel = r['task'],r['panel']
        keys = {'Full field':'full','Public benchmarks':'public','Previous field':'history'}
        refs = [keys[r['view']]] if r['view'] in keys else []
        if r['comparison']==before[task,panel]['nominee']:
            refs.append('previous')
        if r['comparison']==MATCHED[task]:
            refs.append('matched')
        for ref in refs:
            rows.append(dict(study=r['study'],task=task,panel=panel,nominee=r['nominee'],reference=ref,
                             winner=r['winner'],metric=r['error_metric'],unit=r['resampling_unit'],
                             loss=r['nominee_error'],baseline=r['best_rival_error'],gain=r['gain'],
                             pct=r['gain_percent'],level=r['confidence'],lower=r['lower_gain'],
                             upper=r['upper_gain'],draws=r['draws'],min_omit=r['min_omit'],
                             min_omit_pct=r['min_omit_pct']))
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
    page = TEMPLATE.replace('1011–1015','1031–1036').replace('systems_round1011','systems_round1031')
    page = page.replace('systems_changes1015','systems_changes1036')
    page = page.replace(' The two division models were evaluated on the same recordings.','')
    start = page.index('<th>vs prior')
    end = page.index('</tr></thead>',start)
    page = page[:start]+''.join(f'<th>vs {title}</th>' for title in TITLES.values())+page[end:]
    intro = """The prior nominees are from 1025 for protein, 1026 for growth, 1029 for citrate and 1035 for division.
The protein results are provisional. Independent score checks reached four of six cohorts before the pause.
Growth uses 2,048 resampling attempts here. The detailed study also reports 32,768 attempts for fixed rivals.
Matched inputs use the full protein and division groups, the historical grid comparisons for growth,
and the registered citrate group without candidate mixtures. The expanded fields include extra plate
information for some growth methods and candidate mixtures for citrate. The matched and full columns
can therefore refer to identical forecasts. The prior field includes the preceding nominee and its competitors.
"""
    page = page[:page.index('The prior model is')]+intro+page[page.index('Public comparisons include'):]
    page = page.replace('against the full field for division','for both matched and full division fields')
    return page.replace('COUNTS',''.join(counts)).replace('TABLE_ROWS',''.join(body))


if __name__=='__main__':
    rows = collect()
    with (ROOT/'systems_changes1036.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/'systems_changes1036.html').write_text(render(rows))
