"""Show what changed relative to the prior round, public benchmarks and full field separately."""
import csv
import hashlib
from html import escape
import io
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results'
PREVIOUS = '7fda0224fb5e6afa1c15ebcb230713eb04d98ff0e86d83ede02660f929bb1e6c'
CURRENT = '070b4c9defaaa10682f57a476edeed13c062d2a191a1ef79bdd480aae9b76119'
MODELS = {1011:'Companion errors',1012:'Dose surfaces',1013:'Joint protein ranks',
          1014:'Shared boundaries',1015:'Split timing'}
LABELS = {'Clemson20':'Clemson 20×','Kidney':'Texas kidney','Texas':'Texas lung',
          'Michigan':'Michigan brain','Immuno':'ImmunoMicrobiome'}


def source(name,pin):
    raw = (ROOT/(name+'.csv')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin:
        raise ValueError(f'Changed source {name}')
    return csv.DictReader(io.StringIO(raw.decode()))


def previous():
    last = {}
    for r in source('systems_progress1010',PREVIOUS):
        key = r['task'],r['panel']
        if key not in last or int(r['study'])>int(last[key]['study']):
            last[key] = r
    return last


def check(rows):
    prior = previous()
    expected = {(study,panel,ref) for (task,panel) in prior
                for study in {'Division':[1014,1015],'Growth':[1012],'Citrate':[1011],'Protein':[1013]}[task]
                for ref in (['previous','public','full'] if task in ('Division','Protein') else ['previous','full'])}
    loss = {}
    for r in rows:
        key = r['study'],r['panel'],r['reference']
        earlier = prior[r['task'],r['panel']]
        if key not in expected:
            raise ValueError(f'Unexpected row {key}')
        expected.remove(key)
        if key[2]=='previous' and (r['winner']!=earlier['nominee'] or
                abs(r['baseline']-float(earlier['nominee_error']))>1.e-12):
            raise ValueError('Earlier method or error changed')
        if not (all(math.isfinite(r[k]) for k in ('lower','upper','gain','pct','baseline','loss'))
                and 0<r['baseline'] and r['loss']>=0 and r['lower']<=r['upper']
                and abs(loss.setdefault(key[:2],r['loss'])-r['loss'])<1.e-12
                and r['metric']==earlier['error_metric']
                and abs(r['baseline']-r['loss']-r['gain'])<1.e-11
                and abs(100*r['gain']/r['baseline']-r['pct'])<1.e-8):
            raise ValueError(f'Inconsistent errors {key}')
    if expected:
        raise ValueError(f'Missing comparisons {expected}')


def collect():
    prior = previous()
    rows = []
    for r in source('systems_round1011',CURRENT):
        if r['panel_role']!='primary' or r['schedule_role']!='main' or float(r.get('margin') or 0):
            continue
        task,panel = r['task'],r['panel']
        if r['view']=='Full field':
            ref = 'full'
        elif r['view']=='Public benchmarks':
            ref = 'public'
        elif r['comparison']==prior[task,panel]['nominee']:
            ref = 'previous'
        else:
            continue
        level = '99375' if task=='Division' and ref=='full' else '975'
        rows.append(dict(study=int(r['study']),task=task,panel=panel,nominee=r['nominee'],reference=ref,
                         winner=r['winner'],metric=r['error_metric'],unit=r['resampling_unit'],
                         loss=float(r['nominee_error']),baseline=float(r['best_rival_error']),
                         gain=float(r['gain']),pct=float(r['gain_percent']),level=float('.'+level),
                         lower=float(r['lower'+level]),upper=float(r['upper'+level])))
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
    body = []
    for k,panel in sorted({key[:2] for key in by_key}):
        f = by_key[k,panel,'full']
        body.append(f'<tr data-task="{f["task"]}"><th>{LABELS.get(panel,panel)}'
                    f'<small>{k} · {MODELS[k]}</small><small>{f["loss"]:.6g} {f["metric"]}</small></th>'
                    +''.join(cell(by_key.get((k,panel,j))) for j in ('previous','public','full'))+'</tr>')
    counts = []
    for key,label in [('previous','prior models'),('public','public benchmarks'),('full','strongest alternatives')]:
        use = [r for r in rows if r['reference']==key]
        counts.append(f'<span><b>{sum(r["lower"]>0 for r in use)} / {len(use)}</b> vs {label}</span>')
    return TEMPLATE.replace('COUNTS',''.join(counts)).replace('TABLE_ROWS',''.join(body))


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Virtual cell · What improved?</title><style>
*{box-sizing:border-box}body{max-width:1280px;margin:auto;padding:28px 4%;font:16px/1.45 system-ui;color:#162f3b;background:#faf9f5}
a{color:#05665e}p{max-width:95ch}h1{margin:.65em 0 .25em;font-size:clamp(28px,4vw,47px);letter-spacing:-.04em}
nav,section{display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between}nav{font-size:.92em;border-bottom:1px solid #b5c5c6;padding-bottom:12px}
section span{background:#173d49;color:white;border-radius:8px;flex:auto;padding:12px 20px}section b{display:block;font-size:26px}
div{overflow:auto;max-height:73vh;margin:12px 0;border:1px solid #c8d6d3;border-radius:8px}table{border-collapse:separate;border-spacing:0;width:100%;text-align:left;background:white;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #dfe5e3;vertical-align:top;min-width:190px}thead th{position:sticky;top:0;background:#e4eeec;z-index:2}
tbody th{position:sticky;left:0;background:#fff;z-index:1}strong{font-size:16px;margin-right:6px}
small{display:block;color:#475f6d;font-size:12px;font-weight:400;overflow-wrap:anywhere}
.ahead{background:#edf8f2;color:#006449}.behind{background:#fef2e9;color:#943307}.empty{color:#61717e}
select{font:inherit;border:1px solid #8da6af;border-radius:6px;background:white;padding:5px 9px}
@media(max-width:700px){body{padding:18px 12px}tbody th{min-width:125px}td{min-width:214px}thead th{min-width:125px}}
</style></head>
<body><nav><b>VIRTUAL HUMAN CELL · 1011–1015</b><span>
<a href="../docs/systems_round1011_results.md">Study report</a> · <a href="systems_round1011.html">All comparisons</a> ·
<a href="systems_changes1015.csv" download>CSV</a></span></nav>
<h1>What improved?</h1>
<p>Each count shows how often the paired interval was entirely in our favor. These historical comparisons reuse data. The two division models were evaluated on the same recordings.</p>
<section>COUNTS</section>
<p>A positive percentage means less error. Δ is the absolute reduction in the error units at left.
Brackets show paired 97.5% intervals, or 99.375% against the full field for division.
Uncertain means the interval includes zero. A lead in this table alone does not establish replication.</p>
<label>Task <select id="task"><option value="">All tasks</option><option>Protein</option><option>Division</option>
<option>Growth</option><option>Citrate</option></select></label>
<div tabindex="0"><table aria-label="Paired performance changes"><thead><tr><th>Panel and model</th>
<th>vs prior round nominee</th><th>vs public benchmarks</th><th>vs strongest alternative</th></tr></thead>
<tbody>TABLE_ROWS</tbody></table></div>
<p>The prior model is the last nominee through study 1010 for that task. The protein model also tied or nearly matched an older model (991) on all six panels. Public comparisons include conventional combinations
for protein and two classifiers with 1,536 context examples for division. The full field includes earlier project models
and controls. The best group member was selected again in each paired draw. Each cell names the reference at the point estimate.</p>
<script>
document.getElementById('task').onchange=function(){
 for(const row of document.querySelectorAll('tbody tr')) row.hidden=!!this.value&&row.dataset.task!==this.value;
}
</script></body></html>"""


if __name__=='__main__':
    rows = collect()
    with (ROOT/'systems_changes1015.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/'systems_changes1015.html').write_text(render(rows))
