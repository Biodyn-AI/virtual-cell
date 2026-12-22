"""One historical candidate per task, with previous leaders and later tests kept separate."""
import csv
import gzip
from hashlib import sha256
from html import escape
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results'
NAMES = {'Texas':'Texas lung','Kidney':'Texas kidney','Michigan':'Michigan brain',
         'Clemson20':'Clemson 20×','Clemson10':'Clemson 10×'}
COLUMNS = dict(matched='Strongest matched alternative',history='Best in the preceding field',
               previous='Previous candidate or fixed reference',public='Public subset',expanded='Expanded field',
               conventional='Conventional regressors',flat='No change in RNA')
RNA_ROUNDS = (1050,1053,1061,1065,1067)


def credible(v):
    return min(v['gain'],v['lower'],v['worst'])>0


def is_latest(r):
    return r['study'] in (1068,1070,1071,1072) and r['panel']!='Clemson 10×'


def records(include_protein=True,followups=False):
    rows = []
    def study(number,file):
        buf = (ROOT/file).read_bytes()
        def add(site,task,metric,loss,comparisons):
            row = dict(study=number,panel=NAMES.get(site,site),task=task,metric=metric,error=loss,
                       source=file,sha256=sha256(buf).hexdigest(),
                       core=number in (1045,1046,1047,1048) and site!='Clemson10')
            for key,(name,winner,value,interval,worst,scale) in comparisons.items():
                gain = value-loss
                row[key] = dict(reference=name,winner=winner,error=value,gain=gain,pct=100*gain/value,
                                lower=interval[0],upper=interval[1],worst=worst,omission_unit=scale)
            rows.append(row)
        content = gzip.decompress(buf) if file.endswith('.gz') else buf
        if '.csv' in file:
            return add,csv.DictReader(io.StringIO(content.decode()))
        archive = json.loads(content)
        assert archive['study']==number
        return add,archive
    add,growth = study(1046,'growth1046_scores.json')
    for key,site in [('FF_date','SRI'),('FG_date','Pittsburgh')]:
        p = growth['panels'][key]
        contrasts = {}
        for role,ref in [('matched','matched'),('history','prior_matched'),('previous','crossed1039'),('expanded','all')]:
            q = p['groups'][ref]
            limits = q['fixed_ci' if role=='previous' else 'ci']['0.975']
            contrasts[role] = ref,q['winner'],q['mae'],limits,q['worst_deletion'],'points'
        add(site,'Drug combination growth','MAE points',p['mae'],contrasts)
    division_rounds = [(1047,'crossover1042','history1042'),(1049,'switch1047','history1047')]
    if followups:
        division_rounds.extend([(1058,'motion1049','history1049'),(1062,'link1058','history1058'),
                                (1068,'cadence1062','history1062')])
    for num,prior,history in division_rounds:
        add,division = study(num,f'division{num}_scores.json')
        for site,masks in division['panels'].items():
            p = masks['all']
            contrasts = {}
            for role,ref in [('matched','full'),('history',history),('previous',prior),('public','public')]:
                q = p['comparisons'][ref]
                contrasts[role] = ref,q['winner'],q['brier'],q['absolute']['975'],q['omission'][0],'Brier'
            add(site,'Division within two hours','Brier',p['nominee'],contrasts)
    add,citrate = study(1045,'citrate1045_summary.csv.gz')
    selected = {(q['site'],q['comparison']):q for q in citrate if
                q['draws']=='65536' and not float(q['margin']) and q['endpoint']=='TV'}
    for site in ('Michigan','Texas','Kidney'):
        contrasts = {}
        for role,ref in [('matched','field'),('history','previous'),('previous','flow1038'),('expanded','expanded')]:
            q = selected[site,ref]
            limits = [float(q[k]) for k in ('lower975','upper975')]
            contrasts[role] = ref,q['winner'],float(q['rival_loss']),limits,float(q['min_omit']),'TV'
        add(site,'Citrate fractions','total variation',float(selected[site,'field']['loss']),contrasts)
    protein_rounds = [(1048,'transport1044')] if include_protein else []
    if include_protein and followups:
        protein_rounds.extend([(1059,'rehearse1048'),(1070,'context1059')])
    for num,prior in protein_rounds:
        add,protein = study(num,f'protein{num}_scores.json.gz')
        for site,p in protein['sites'].items():
            contrasts = {}
            for role,ref in [('matched','full'),('history','previous'),('previous',prior),('public','public')]:
                q = p[ref]
                contrasts[role] = ref,q['winner'],q['rival'],q['absolute']['65536']['97.5'],min(q['omissions']),'%'
            add(site,'Missing protein ranks','rank MSE',p['full']['loss'],contrasts)
    if followups:
        growth_followups(study)
        transfer_followups(study,1060,'sphere1056')
        transfer_followups(study,1072,'robust1060')
        rna_followups(study)
    return rows


def rna_references(number):
    # Keep each study's prespecified competition, even as the transfer field grows.
    if number==1050:
        return dict(matched='combined',flat='unchanged',expanded='wider',previous='parent')
    if number in (1053,1061):
        return dict(matched='local',flat=f'{number}.flat',expanded='union',
                    previous='early' if number==1053 else 'mixture')
    return dict(matched='transfer',flat=f'{number}.flat',expanded='wider',history='previous',
                previous={1065:'shared',1067:'calibrated'}[number])


def rna_followups(study):
    for number in RNA_ROUNDS:
        tag = 'early' if number==1050 else 'trajectory'
        add,source = study(number,f'{tag}{number}_scores.json.gz')
        refs = rna_references(number)
        for key,lab in [('GSE69822','Kiselev'),('Weizmann','Weizmann')]:
            for genes in ('coding','modeled'):
                panel = source['panels'][f'{key}_{genes}']
                nominee = panel[refs['matched']]
                contrasts = {}
                for role,ref in refs.items():
                    q = panel[ref]
                    assert q['model']==nominee['model'] and q['loss']==nominee['loss']
                    interval = q['lower_97_5'],q['upper_97_5']
                    contrasts[role] = ref,q['winner'],q['rival_loss'],interval,min(q['omissions']),'log₂'
                add(f'{lab} · {genes}',nominee['model'],'MAE log₂',nominee['loss'],contrasts)


def growth_followups(study):
    sites = [('FF_date','SRI'),('FG_date','Pittsburgh')]
    for number,fixed,title in [(1052,'attention1046','Robust growth correction'),
                               (1057,'plain1057','Growth with one common start'),
                               (1063,'unshrunk1052','Growth response sensitivity'),
                               (1071,'uniform1057','Growth from dose profiles')]:
        add,source = study(number,f'growth{number}_scores.json')
        for key,site in sites:
            p = source['panels'][key]
            contrasts = {}
            for role,ref in [('matched','matched'),('history','prior_matched'),('previous',fixed),('expanded','all')]:
                q = p['groups'][ref]
                limits = q['fixed_ci' if role=='previous' else 'ci']['0.975']
                contrasts[role] = ref,q['winner'],q['mae'],limits,q['worst_deletion'],'points'
            add(site,title,'MAE points',p['mae'],contrasts)

    # The full correction was a control in 1052. Keep the paired comparison against the
    # previous winner distinct from each bootstrap's best member of the previous field.
    add,extra = study(1052,'growth1052_exploratory.json')
    file = ROOT/'growth1052_scores.json'
    assert sha256(file.read_bytes()).hexdigest()==extra['score']
    full = json.loads(file.read_bytes())
    for key,site in sites:
        x = extra['panels'][key]
        p = full['panels'][key]
        control = 'unshrunk1052'
        q = x['attention1046'][control]
        error = q['candidate']
        earlier = p['screen'][control]['prior_matched']
        best,winner = min((v['mae'],k) for k,v in p['screen'].items() if k!=control)
        assert best<min(p['mae'],p['groups']['prior']['mae']) and p['groups']['prior_matched']['winner']=='attention1046'
        contrasts = dict(previous=('attention1046','attention1046',q['reference'],q['fixed_ci']['0.975'],
                                    q['worst_deletion'],'points'),
                         history=('prior_matched','attention1046',q['reference'],earlier['ci']['0.975'],
                                  earlier['worst_deletion'],'points'))
        for role,ref in [('matched','matched'),('expanded','all')]:
            delta = x['reselected'][control][ref]
            assert abs(error+delta['gain']-best)<1.e-12
            contrasts[role] = ref,winner,best,delta['ci']['0.975'],delta['worst_deletion'],'points'
        add(site,'Full neural correction · exploratory','MAE points',error,contrasts)


def transfer_followups(study,number,previous):
    add,source = study(number,f'citrate{number}_summary.csv.gz')
    records = {(q['site'],q['comparison']):q for q in source if q['draws']=='65536' and
               float(q['margin'])==0 and q['endpoint']=='TV' and q['method']=='sample'}
    for site in ('Michigan','Texas','Kidney'):
        comparisons = {}
        for role,ref in [('matched','field'),('history','previous'),('previous',previous),
                         ('expanded','expanded'),('conventional','conventional')]:
            r = records[site,ref]
            bounds = [float(r['lower975']),float(r['upper975'])]
            comparisons[role] = ref,r['winner'],float(r['rival_loss']),bounds,float(r['min_omit']),'TV'
        add(site,'Citrate transfer across programs','total variation',float(records[site,'field']['loss']),comparisons)


def csv_text(rows):
    out = io.StringIO()
    fields = ['study','core','panel','task','metric','error','comparison','reference','winner',
              'rival_error','gain','pct','lower','upper','worst','omission_unit','source','sha256']
    writer = csv.DictWriter(out,fields,lineterminator='\n')
    writer.writeheader()
    for r in rows:
        for key in COLUMNS:
            if key in r:
                v = {**r[key]}
                v['rival_error'] = v.pop('error')
                writer.writerow(dict({k:x for k,x in r.items() if k not in COLUMNS},comparison=key,**v))
    return out.getvalue()


def render(rows):
    latest = [r for r in rows if is_latest(r)]
    core = [r for r in rows if r['core']]
    def tally(selected,key,robust=False):
        subset = [r[key] for r in selected if key in r]
        won = sum(credible(v) if robust else v['gain']>0 for v in subset)
        return f'{won}/{len(subset)}'

    def margin(v):
        sign = 'lead' if v['pct']>0 else 'gap'
        return f'<b class="{sign}">{v["pct"]:+.3f}%</b>'

    def panel(r):
        cells = []
        for k,title in COLUMNS.items():
            if k not in r:
                continue
            v = r[k]
            cells.append(f"""<tr><td>{title}<small>{escape(v['winner'])}</small></td>
                <td>{v['error']:.8g}</td><td>{margin(v)}</td>
                <td>[{v['lower']:+.5g}, {v['upper']:+.5g}]</td>
                <td>{v['worst']:+.5g} {escape(v['omission_unit'])}</td></tr>""")
        kind = 'rna' if 'flat' in r else 'core' if r['core'] else 'extra'
        now = is_latest(r)
        second = r['flat'] if kind=='rna' else r['previous'] if now else r['history']
        return f"""<details data-kind="{kind}" data-latest="{'yes' if now else 'no'}"><summary><span>{escape(r['panel'])}</span>
            <span>{escape(r['task'])} · {r['study']}</span>
            <span>{margin(r['matched'])}</span><span>{margin(second)}</span></summary>
            <p>Candidate error <b>{r['error']:.8g} {escape(r['metric'])}</b>
            &nbsp; · &nbsp; <a href="{r['source']}">Underlying scores</a></p><div>
            <table><thead><tr><th>Reference</th><th>Rival error</th><th>Gain</th>
            <th>97.5% interval, error units</th><th>Worst omission</th></tr></thead>
            <tbody>{''.join(cells)}</tbody></table></div></details>"""

    cards = ''.join(f'<article><strong>{tally(latest or core,k,robust)}</strong>{label}</article>' for k,robust,label in [
        ('previous',False,'Lower error than the earlier model'),('previous',True,'Earlier model beaten under both checks'),
        ('public',True,'Public subset beaten under both checks'),('matched',False,'Leads over all matched rivals')])
    groups = []
    extra = [r for r in rows if not r['core'] and not is_latest(r) and 'flat' not in r]
    initial = (f"The initial candidates led on {tally(core,'matched')} panels against all matched alternatives. "
               f"{tally(core,'matched',True)} passed both checks. The two early growth leads were later overtaken.")
    for selected,label,description in [
        (latest,'Latest four studies','Earlier models are 1062 for division, 1059 for protein, 1057 for growth with a common formula, and 1060 for citrate.'),
        (core,'Initial four studies',initial),
        (extra,'Secondary panels and other studies','Clemson 10× is a secondary sensitivity check.')]:
        if not selected:
            continue
        panels = ''.join(panel(r) for r in selected)
        second = 'vs earlier model' if selected is latest else 'vs prior field'
        groups.append(f"""<h2>{label}</h2><p>{description}</p><div class="legend"><span>Panel</span><span>Task · study</span>
                    <span>vs matched</span><span>{second}</span></div>{panels}""")
    rna = ''.join(panel(r) for r in rows if 'flat' in r)
    if rna:
        groups.append(f"""<h2>Supplement · RNA response to EGF</h2>
        <p>These panels are outside the totals. Each compares mean absolute log₂ error across
        measured changes in the coding genes or their modeled subset. Weizmann gives two assays
        from one research program equal weight. The last column compares with predicting no change.</p>
        <p>Study 1050 compares with direct simulations and early-response controls. Studies 1053
        and 1061 each use their own transfer controls. From 1065 onward the matched set includes
        earlier transfer models with the same permitted inputs.</p>
        <p>The expanded field allows other measurements. The <a href="../docs/trajectory1064_eligibility.md">1064 audit</a>
        traced the leading 1061 alternatives to separate Weizmann experiments. They use different
        inputs at Kiselev and share investigators with the Weizmann recipients.</p>
        <div class="legend"><span>Panel</span><span>Candidate · study</span>
        <span>vs matched</span><span>vs no change</span></div>{rna}""")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual cell · Historical task comparisons</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f6f7f4;color:#142d3c;font:16px/1.45 system-ui}}
main{{max-width:1090px;margin:auto;padding:36px 22px 65px}}
header{{border-top:5px solid #00665c;padding-top:18px}}
header b,.legend{{text-transform:uppercase;letter-spacing:.07em;color:#456074;font-size:.78rem}}
h1{{font:600 clamp(28px,4vw,47px)/1.14 Georgia;margin:13px 0}}h2{{margin:34px 0 12px;font-size:1.28rem}}
p{{max-width:84ch;color:#375366}}nav{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:24px 0}}
article{{padding:14px 18px;background:#dfeee9;font-size:.88rem;border-radius:8px}}
strong{{display:block;font:600 2rem/1.3 system-ui}}a,button{{color:#005a57}}
button{{font:inherit;border:1px solid #72928f;padding:5px 13px;border-radius:5px;background:white;cursor:pointer}}
.legend,summary{{display:grid;grid-template-columns:1.2fr 2fr .9fr .9fr;gap:8px;align-items:center;padding:11px 16px}}
summary{{cursor:pointer;font-weight:600}}summary span:nth-child(2){{font-size:.87rem;font-weight:450;color:#40576a}}
summary span:first-child:before{{content:'＋';color:#00665c;margin-right:8px}}details[open] summary span:first-child:before{{content:'−'}}
details{{border:1px solid #dfe5e2;background:white;border-radius:6px;margin:5px 0}}
details p,details div{{margin:8px 18px 16px;overflow:auto}}
.legend span:nth-child(n+3),summary span:nth-child(n+3),th,td{{text-align:right;font-variant-numeric:tabular-nums}}
.lead{{color:#006350}}.gap{{color:#9e3a18}}small{{display:block;max-width:38ch;overflow-wrap:anywhere;color:#536778}}
table{{border-collapse:collapse;font-size:.85rem;width:100%}}td,th{{border-top:1px solid #d6e0e2;padding:8px 6px;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left;white-space:normal;min-width:12rem}}
@media(max-width:720px){{nav{{grid-template-columns:1fr 1fr}}main{{padding:18px 10px}}.legend,summary{{grid-template-columns:1.4fr 1fr 1fr;font-size:.85rem;padding:10px 6px}}.legend span:nth-child(2){{display:none}}summary span:nth-child(2){{grid-row:2;grid-column:1/-1}}}}
@media print{{button{{display:none}}details{{break-inside:avoid}}}}
</style><main><header><b>Human virtual cell · Historical data · December 2026</b>
<h1>How close are the predictions?</h1>
<p>Positive percentages mean lower error. The totals cover one model per task on 13 historical panels.
The public comparison covers division and missing proteins only. The matched comparison includes
specialists and new controls. Both checks require a positive 97.5% paired lower bound and a lead
after every designated omission. Select a panel to inspect errors and uncertainty.</p></header>
<nav>{cards}</nav><button id="toggle">Expand all panels</button> &nbsp;
<a href="rounds1048.csv">Download comparisons</a> &nbsp; <a href="../docs/rounds1048_results.md">Read the report</a>
{''.join(groups)}
<h2>How to read these results</h2>
<p>Study 1052's full neural correction was a control chosen for closer study after scoring.
Study 1057 uses the same starting rule at both sites. Study 1060 excludes all tumor outcomes from the
receiving research program. Study 1058 uses additional tracked cells, so its earlier field had less information.
Study 1059 uses all six forecast markers to help calibrate individual predictions.
Study 1062 adds intermediate 15-minute observations at Clemson. Granada retains half-hour sampling.
Study 1068 learns from pairs of cells with similar histories and different outcomes.</p>
<p>Study 1070 uses the profiles of neighboring cells from the same person to adjust the protein
predictions. Study 1071 uses historical support and the dose profiles of each well.
Study 1072 uses the reference tissue to calibrate a chemical estimate of citrate composition.
The <a href="../docs/protein1073_results.md">protein</a> and
<a href="../docs/trajectory1074_results.md">RNA</a> supplements also compare methods that
use a single rule across cohorts.</p>
<p>The two checks require a positive 97.5% paired lower bound and a lead after every designated omission.
The best rival is chosen again for every draw and omission. Intervals use absolute error units.
The protein omission margin uses percent. Each task has its own error scale.</p>
<p>Growth uses historical drug grids and a starting rule that distinguishes sites by their batch designs.
Division measures observed splits at two hours. The public subset comprises two classifiers for division
and 590 conventional and public combinations for protein ranks. The Texas series share one research program.
These panels have guided development. Independent confirmation is still required.</p>
</main><script>
const button=document.getElementById('toggle'),items=[...document.querySelectorAll('details')];
function update(){{button.textContent=items.every(item=>item.open)?'Collapse all panels':'Expand all panels'}}
button.onclick=()=>{{const show=items.some(item=>!item.open);items.forEach(item=>item.open=show);update()}};
items.forEach(item=>item.ontoggle=update);
</script></html>"""


if __name__=='__main__':
    rows = records(followups=True)
    (ROOT/'rounds1048.html').write_text(render(rows),encoding='utf-8')
    (ROOT/'rounds1048.csv').write_text(csv_text(rows),encoding='utf-8')
