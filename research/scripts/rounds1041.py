"""Reproduce the 13-panel dashboard using only reviewed historical summaries."""
import csv
import gzip
from hashlib import sha256
from html import escape
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results'
SOURCES = {1038:'citrate1038_summary.csv.gz', 1039:'growth1039_scores.json',
           1040:'division1040_scores.json', 1041:'protein1041_scores.json.gz',
           1042:'division1042_scores.json'}
PINS = {
    1038:'a57a499b4ba2409ea994bda98c7dcb454dab2661a9f27687a825bd59c2fbf6a5',
    1039:'7a116dc481913536f794880ac7935c14ad8b422330f9702ba107678fce312bb1',
    1040:'4fe5dcad6459388accf18929090f74b5b9f95489365264c296888a3555c8532b',
    1041:'74406dfe117724f7f7aff8d65e56792a2e814eeb31c9b5cc563a3daa45fac0a1',
    1042:'fe801ea24252657777aa69416ee68df05853aba7b02ae0bc5641aee66f3ba3f3'}
# The division follow-up revisits the same recordings. Never add it to the core denominator.
STUDIES = {
    1041:('Protein ranks','conditional1041','rank MSE','Matched screen',
          'Six hidden markers from five visible markers and 128 paired cells per person. '
          'The public subset has 590 conventional and public combinations. The screen omits new mixtures with older predictions.'),
    1038:('Citrate fractions','flow1038','total variation','Primary field',
          'Six fractions given their measured sum. The primary field excludes mixtures with the nominee. '
          'Expand a row for the larger field. Both Texas series come from one program.'),
    1039:('Combination growth','crossed1039','MAE points','Matched growth',
          'Middle dose of a two-drug grid. The starting rule uses batch composition as a site proxy. '
          'Matching covers access to historical grids. Design information differs. Expand for the broader screen.'),
    1040:('Cell division','transition1040','Brier','Full field',
          'Probability of an observed split within two hours. All decisions included. '
          'Clemson 10× is secondary. The public group compares TabICL and TabDPT at their original context sizes.'),
    1042:('Division follow-up','crossover1042','Brier','Full field',
          'The same three panels appear again. Earlier results informed this starting rule. '
          'This comparison adds no independent replication and contributes no rows to the totals above.')}
NAMES = {'Texas':'Texas lung','Kidney':'Texas kidney','Michigan':'Michigan brain',
         'Clemson20':'Clemson 20×','Clemson10':'Clemson 10×'}


def source(study):
    content = (ROOT/SOURCES[study]).read_bytes()
    if sha256(content).hexdigest()!=PINS[study]:
        raise ValueError(f'Unexpected score file for study {study}')
    if SOURCES[study].endswith('.gz'):
        content = gzip.decompress(content)
    if study==1038:
        return csv.DictReader(io.StringIO(content.decode()))
    scores = json.loads(content)
    if scores['study']!=study:
        raise ValueError('Study mismatch')
    return scores


def row(study,site,role,key,loss,rival,winner,count,draws,interval,relative,minimum,n,unit):
    task,nominee,metric,field,_ = STUDIES[study]
    lower,upper = relative or (None,None)
    stage = 'follow-up' if study==1042 else 'secondary' if site=='Clemson10' else 'core'
    return dict(study=study,round=stage,task=task,
                panel=NAMES.get(site,site),nominee=nominee,role=role,reference=key,
                headline=stage=='core' and role!='expanded',
                field=field if role=='matched' else role,winner=winner,rivals=count,metric=metric,
                loss=loss,rival_loss=rival,gain=rival-loss,gain_percent=100*(rival-loss)/rival,
                lower_975=interval[0],upper_975=interval[1],lower_975_percent=lower,
                upper_975_percent=upper,draws=draws,omitted_one=unit,omissions=n,
                worst_omission=minimum,omission_unit='%' if study==1041 else metric,
                source=SOURCES[study],source_sha256=PINS[study])


def comparisons():
    rows = []
    for site,packet in source(1041)['sites'].items():
        for key,role in [('full','matched'),('public','public'),('shared1037','previous')]:
            q = packet[key]
            rows.append(row(1041,site,role,key,q['loss'],q['rival'],q['winner'],q['rivals'],65536,
                            q['absolute']['65536']['97.5'],q['intervals']['65536']['97.5'],
                            min(q['omissions']),len(q['omissions']),'person'))
    roles = {'field':'matched','expanded':'expanded','bridge1032':'previous'}
    for q in source(1038):
        if q['draws']!='65536' or float(q['margin']) or q['comparison'] not in roles:
            continue
        key = q['comparison']
        rows.append(row(1038,q['site'],roles[key],key,float(q['loss']),float(q['rival_loss']),
                        q['winner'],int(q['competitors']),65536,
                        [float(q['lower975']),float(q['upper975'])],
                        [float(q['lower975_pct']),float(q['upper975_pct'])],
                        float(q['min_omit']),int(q['donors']),'person'))
    growth = source(1039)['panels']
    for code,site in [('FF_date','SRI'),('FG_date','Pittsburgh')]:
        panel = growth[code]
        for key,role,count in [('matched','matched',9091),('all','expanded',117737),
                               ('conditional1033','previous',1)]:
            q = panel['groups'][key]
            # Use the longer paired evaluation for the fixed previous nominee.
            prefix = 'fixed_' if role=='previous' else ''
            rows.append(row(1039,site,role,key,panel['mae'],q['mae'],q['winner'],count,
                            panel[prefix+'draws'],q[prefix+'ci']['0.975'],None,
                            q['worst_deletion'],panel['omissions'],'pair, line or date'))
    for study,previous in [(1040,'direction_joint'),(1042,'transition1040')]:
        for site,masks in source(study)['panels'].items():
            panel = masks['all']
            for key,role,count in [('full','matched',panel['rivals']),('public','public',2),
                                   (previous,'previous',1)]:
                q = panel['comparisons'][key]
                rel = q['relative']['975'] if q['relative'] else None
                rows.append(row(study,site,role,key,panel['nominee'],q['brier'],q['winner'],count,
                                panel['draws'],q['absolute']['975'],rel,q['omission'][0],
                                panel['units'],'recording'))
    if len(rows)!=51 or len({(r['study'],r['panel'],r['role']) for r in rows})!=51:
        raise ValueError('Incomplete comparison set')
    return rows


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def signed(x):
    return f'{x:+.4g}'.replace('-', '−')


def cell(r,label):
    if not r:
        return f'<span data-label="{label}"><small>No public comparison</small></span>'
    low,high = r['lower_975_percent'],r['upper_975_percent']
    if low is not None:
        interval = f'[{signed(low)}, {signed(high)}]%'
    else:
        interval = f"[{signed(r['lower_975'])}, {signed(r['upper_975'])}] {r['metric']}"
    cls = 'better' if r['lower_975']>0 else 'worse' if r['upper_975']<0 else 'uncertain'
    return (f'<span class="{cls}" data-label="{label}"><b>{signed(r["gain_percent"])}%</b>'
            f'<small>{interval}</small></span>')


def detail(r):
    label = dict(previous='Previous nominee',public='Public subset',expanded='Expanded field').get(
        r['role'],r['field'])
    estimate = f"{signed(r['gain'])} [{signed(r['lower_975'])}, {signed(r['upper_975'])}]"
    return (f'<tr><th scope="row">{label}<small>{r["rivals"]:,} compared</small></th>'
            f'<td>{escape(r["winner"])}<small>Loss {r["rival_loss"]:.7g}</small></td>'
            f'<td>{estimate}<small>{r["draws"]:,} draws</small></td>'
            f'<td>{signed(r["worst_omission"])} {r["omission_unit"]}</td></tr>')


def panel(block):
    r = block['matched']
    label = r['panel'] + (' · secondary' if r['panel']=='Clemson 10×' else '')
    grid = ''.join(cell(block.get(role),title) for role,title in HEADINGS)
    details = ''.join(detail(block[k]) for k in ('matched','expanded','public','previous') if k in block)
    return f"""<details><summary><strong>{label}</strong>{grid}</summary>
    <div class="more">Nominee loss <b>{r['loss']:.7g} {r['metric']}</b> · {r['omissions']:,} omissions,
    one {r['omitted_one']} at a time
    <table><thead><tr><th>Set</th><th>Best at the mean</th><th>Absolute gain [97.5%]</th>
    <th>Worst omission</th></tr></thead><tbody>{details}</tbody></table></div></details>"""


HEADINGS = [('matched','Strongest matched'),('public','Public subset'),('previous','Previous nominee')]


def render(rows):
    totals = []
    for role,label in HEADINGS:
        eligible = [r for r in rows if r['headline'] and r['role']==role]
        wins = sum(r['gain']>0 for r in eligible)
        if role=='public':
            label = 'Public subset · primary only'
        totals.append(f'<div>{label}<strong>{wins} / {len(eligible)}</strong></div>')
    sections = []
    for study,(task,nominee,metric,field,note) in STUDIES.items():
        groups = {}
        for r in rows:
            if r['study']==study:
                groups.setdefault(r['panel'],{})[r['role']] = r
        caption = ''.join(f'<b>{label}</b>' for _,label in HEADINGS)
        body = ''.join(panel(block) for block in groups.values())
        stem = SOURCES[study].split('_')[0]
        sections.append(f"""<section id="s{study}"><header><h2>{task}</h2>
            <div><a href="../docs/{stem}_results.md">Study {study}</a> ·
            <a href="{SOURCES[study]}">All comparisons ↗</a></div></header>
            <p><b>{nominee}</b> · {metric} · {field}</p><p>{note}</p>
            <div class="titles"><b>Panel</b>{caption}</div>{body}</section>""")
    jumps = ''.join(f'<a href="#s{i}">{labels[0]}</a>' for i,labels in STUDIES.items())
    return PAGE.replace('TOTALS',''.join(totals)).replace('JUMPS',jumps).replace('SECTIONS',''.join(sections))

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual cell | Four prediction tasks</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#152d3d;font:15px/1.45 system-ui,sans-serif}
main{max-width:1070px;margin:auto;padding:28px 22px 60px}a{color:#14587a;text-underline-offset:3px}
h1,h2,p{margin:0}h1{font-size:clamp(28px,4vw,42px);line-height:1.12;letter-spacing:-.04em;margin:10px 0}
h2{font-size:22px;letter-spacing:-.03em}.intro{background:#102e42;color:white;padding:26px 30px;border-radius:16px}
.intro p{color:#d7e6ea;max-width:85ch}.tag{color:#8edbd0;text-transform:uppercase;letter-spacing:.13em;font-weight:650;font-size:12px}
.totals{display:grid;grid-template-columns:repeat(3,1fr);margin-top:20px;gap:12px}.totals div{border-top:1px solid #52717f;padding-top:10px;font-size:14px}
.totals strong{display:block;font-size:28px;letter-spacing:-.03em}
nav,header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
nav{justify-content:flex-start;gap:8px 18px;font-size:14px;margin:17px 0}
nav a:last-child{margin-left:auto;font-weight:bold}
section{margin:18px 0;background:white;box-shadow:0 1px 5px #142b3710;border:1px solid #dfe6ea;border-radius:12px;padding:18px 22px 10px;scroll-margin-top:10px}
section p,.notes,.more{font-size:14px;color:#425869}section p{margin:4px 0}header a{font-size:13px}
.titles,summary{display:grid;grid-template-columns:1.03fr 1.15fr 1fr 1fr;gap:10px;align-items:center}
.titles{color:#405b6e;background:#edf2f4;font-size:13px;padding:7px 10px;margin-top:12px;border-radius:5px}
details+details{border-top:1px solid #e6eaee}summary{cursor:pointer;list-style:none;padding:9px 10px;font-variant-numeric:tabular-nums}
summary::-webkit-details-marker{display:none}summary:hover,summary:focus-visible,details[open] summary{background:#f1f7f8}
summary strong:before{content:'＋';color:#217189;font-weight:500;display:inline-block;width:21px}details[open] strong:before{content:'−'}
small{display:block;font-size:12px;color:#415969}summary small{font-size:13px}.better b{color:#006651}.worse b{color:#a53622}.uncertain b{color:#475762}
.more{padding:10px;overflow:auto}table{width:100%;margin-top:10px;border-collapse:collapse;min-width:620px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px;font-size:13px;overflow-wrap:anywhere;max-width:210px;border-bottom:1px solid #e3eaed}
th{font-weight:620}.notes{margin:14px 0 0}.notes p+p{margin-top:8px}#s1042{border:2px dashed #91a8b7}
button{color:#14587a;background:white;border:1px solid #b2c5ce;padding:7px 12px;border-radius:6px;cursor:pointer;font:inherit}
@media(max-width:735px){main{padding:12px}.intro,section{padding:15px}.totals div{font-size:12px}.totals strong{font-size:21px}
.titles{display:none}summary{grid-template-columns:1fr;gap:4px;padding:12px 0}summary span{display:grid;grid-template-columns:1fr 1fr;align-items:baseline}
summary span:before{content:attr(data-label);font-size:13px;color:#435461}summary small{grid-column:2;font-size:12px}
nav a:last-child{margin-left:0}header{gap:4px}.more{padding:5px 0}section p{font-size:13px}}
@media print{body{background:white}main{padding:0}nav,button{display:none}section{break-inside:avoid;box-shadow:none}.intro{background:white;color:#142e40}.intro p,.tag{color:#33485c}}
</style></head>
<body><main>
<div class="intro"><div class="tag">Virtual cell · Historical tests · Studies 1038–1042</div>
<h1>How often did the model reduce error?</h1>
<p>All 13 primary panels favored a matched rival. The nominees beat the narrower public
subsets on all eight primary panels with public comparisons. Against the previous nominee,
3 of 13 panels showed positive gains throughout the displayed interval and every omission.</p>
<div class="totals">TOTALS</div></div>
<nav>JUMPS<a href="rounds1041.csv" download>Download comparison CSV ↓</a></nav>
<div class="notes"><p><b>Totals count lower mean error.</b> The main comparison covers 13 panels.
The public total covers six protein and two primary division panels. All totals exclude Clemson 10× and the follow-up.</p>
<p>Positive percentages favor the nominee. Brackets show paired 97.5% limits.
Growth uses absolute error points. At Clemson 10× a zero rival loss makes the matched relative interval undefined, so the limits use Brier units.
Green and red mark absolute intervals entirely above or below zero. Slate indicates uncertainty.</p></div>
<nav><button id="toggle" type="button">Show all checks</button>Open a panel for rival names, loss and worst omission.</nav>
SECTIONS
<div class="notes"><p><b>Scope.</b> These historical panels informed development. Controls remain competitors.
The strongest member of each group is reselected for every draw and omission. Intervals condition on issued forecasts.
They can exclude the mean when selection changes. Omissions remove one scoring unit and leave the fitted models fixed.</p>
<p>For protein and citrate the display uses 65,536 draws. Growth uses 2,048 draws across pairs, lines and dates,
and 32,768 for its previous nominee. Clemson uses exact resampling and Granada uses 16,384 recording draws.
The linked comparison files retain other schedules, controls and sensitivity analyses.</p>
<p><b>Tables</b> · <a href="../docs/growth1039_comparisons.md">Growth comparisons</a> ·
<a href="division1040_summary.csv">Division 1040</a> · <a href="division1042_summary.csv">Division 1042</a> ·
<a href="protein1041_comparisons.csv">Protein comparisons</a> ·
<a href="protein1041_verification.json">Independent checks</a></p></div>
</main><script>
const control=document.getElementById('toggle');
const panels=Array.from(document.querySelectorAll('details'));
function label(){control.textContent=panels.every(p=>p.open)?'Close all checks':'Show all checks'}
control.onclick=()=>{const show=panels.some(p=>!p.open);panels.forEach(p=>p.open=show);label()};
panels.forEach(p=>p.ontoggle=label);
</script></body></html>
"""


if __name__=='__main__':
    records = comparisons()
    (ROOT/'rounds1041.csv').write_text(csv_text(records),encoding='utf-8')
    (ROOT/'rounds1041.html').write_text(render(records),encoding='utf-8')
