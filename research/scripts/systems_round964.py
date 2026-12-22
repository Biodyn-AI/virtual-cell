"""Cross-task view of studies 964–972. Retain the unit and schedule of each comparison."""
import csv
import gzip
import io
import json
from scripts.systems_round930 import ROOT, row


def comparisons():
    for study,source,nominee,raw in [(965,'mixtures','population965','mixtures964'),
                                      (970,'gradients','gradient970',''),
                                      (972,'transplant','transplant972','resampling971')]:
        with gzip.open(ROOT/f'systems_protein_{source}_scores.json.gz') as stream:
            scores = json.load(stream)
        for site,contrasts in scores['sites'].items():
            for key,score in contrasts.items():
                subject = nominee
                if key.startswith('previous/'):
                    subject = key.removeprefix('previous/')
                if key.startswith('raw/'):
                    subject = raw+'/shift'
                for draws,limits in score['absolute'].items():
                    view = ''
                    if draws=='65536':
                        view = {'full':'Full field','public':'Public benchmarks',
                                'raw/'+raw+'/natural':'Sampling effect',
                                'raw/'+raw+'/permuted':'Sampling effect'}.get(key,'')
                    yield dict(study=study,nominee=subject,comparison=key,view=view,draws=int(draws),
                               schedule='participant bootstrap',**row(
                        'Protein',site,'five visible','rank MSE','participant',.975,score['loss'],
                        score['rival'],score['gain'],score['percent'],limits['97.5'],score['winner']))

    division = json.loads((ROOT/'systems_division_neighborhood_scores.json').read_bytes())
    for site,scopes in division['panels'].items():
        for scope,panel in scopes.items():
            for key,score in panel['comparisons'].items():
                level = '99375' if key=='full' else '975'
                view = ''
                if site!='Clemson10' and scope=='all':
                    view = {'full':'Full field','public':'Public benchmarks'}.get(key,'')
                yield dict(study=966,nominee='neighborhood_field',comparison=key,view=view,
                           draws=panel['draws'],schedule='recording bootstrap',**row(
                    'Division',site,scope,'Brier','recording',float('0.'+level),panel['nominee'],
                    score['brier'],score['gain'],score['pct'],score['absolute'][level],score['winner']))

    for study,source,nominee in [(967,'cumulants','cumulants967'),(969,'tails','tails969')]:
        with gzip.open(ROOT/f'systems_citrate_{source}_summary.csv.gz','rt') as stream:
            for score in csv.DictReader(stream):
                # Only zero-margin rows estimate a raw difference in errors.
                if float(score['margin']):
                    continue
                draws = int(score['draws'])
                key = score['comparison']
                view = 'Full field' if key=='expanded' and draws==65536 else ''
                yield dict(study=study,nominee=nominee,comparison=key,view=view,draws=draws,
                           schedule=score['method'],**row(
                    'Citrate',score['site'],'held donor','total variation','donor',.975,
                    *[float(score[k]) for k in ('loss','rival_loss','gain','gain_pct')],
                    [float(score[k]) for k in ('lower975','upper975')],score['winner']))

    growth = json.loads((ROOT/'systems_growth_edges_scores.json').read_bytes())
    for code,panel in growth['panels'].items():
        site,scope = code.split('_')
        unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
        for key,score in panel['groups'].items():
            for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                if interval not in score:
                    continue
                view = 'Full field' if key=='all' and scope=='date' else ''
                yield dict(study=968,nominee='edges968',comparison=key,view=view,
                           draws=panel[draws],schedule='crossed '+interval,**row(
                    'Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],scope,'MAE points',unit,.975,
                    panel['mae'],score['mae'],score['gain'],score['pct'],score[interval]['0.975'],score['winner']))


def table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def render(rows):
    # Store values only once, without an external library or internet connection.
    keys = list(rows[0])
    payload = json.dumps([keys,[[r[k] for k in keys] for r in rows]],separators=(',',':'),allow_nan=False)
    return PAGE.replace('DATA_ROWS',payload.replace('<',r'\u003c'))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual cell | What improved?</title>
<style>
*{box-sizing:border-box}body{max-width:1320px;margin:auto;padding:3vw;background:#f6f7f3;color:#142e36;font:16px/1.5 system-ui}
h1{font-size:clamp(28px,4vw,47px);line-height:1.04;margin:.4em 0;letter-spacing:-.03em}
h2{font-size:21px;margin:0}p{max-width:78ch;margin:.5em 0 1em}small{color:#35535c}
section{padding:1.15rem;border:1px solid #d5dfde;background:white;border-radius:12px;margin:1.2em 0}
nav,.controls{display:flex;gap:.45em;flex-wrap:wrap;align-items:center;margin:.9em 0}
button,select,input{font:inherit;background:white;color:#163b47;border:1px solid #adbec1;padding:.42rem .8rem;border-radius:7px;max-width:100%}
button{cursor:pointer}button:disabled{opacity:.5;cursor:default}button[aria-pressed=true]{background:#154c59;color:white}
.scroll{overflow:auto;max-height:68vh}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
th,td{text-align:left;padding:.55em .65em;white-space:nowrap;border-bottom:1px solid #dce5e5}
th{position:sticky;top:0;background:#edf3f3;z-index:1}td:nth-child(4),td:nth-child(5){text-align:right}
.up{color:#076848}.down{color:#983a1d}b{font-weight:650}a{color:#005a77}#count{min-width:9em}
</style>
<main><small>VIRTUAL HUMAN CELL &nbsp; / &nbsp; 19 DEC 2026 &nbsp; / &nbsp; STUDIES 964–972</small>
<h1>What improved?</h1>
<p>Changing the training populations improved two protein networks. Division forecasts beat two public models.
The strongest specialist alternatives still led on every main comparison. All four tasks reuse historical data.</p>
<section><h2>Choose the comparison</h2>
<nav id="views" aria-label="Comparison set"></nav>
<p id="note"></p>
<div class="controls"><label>Task <select id="task"><option value="">All tasks</option><option>Protein</option>
<option>Division</option><option>Citrate</option><option>Growth</option></select></label>
<input aria-label="Filter results" id="search" placeholder="Site, method or study">
<button id="back">Previous</button><span id="count" aria-live="polite"></span><button id="next">Next</button></div>
<div class="scroll"><table><thead><tr><th>Study &amp; task</th><th>Panel</th><th>Comparison</th>
<th>Error reduction</th><th>Gain and paired limits in error units</th><th>Metric</th><th>Candidate</th>
<th>Rival</th><th>Scope</th><th>Resampling</th></tr></thead><tbody id="rows"></tbody></table></div>
<p><small>Positive gains favor the candidate. A percentage compares errors within one task. The next column uses
the original error units. Each draw reselects the leader in a group. Intervals condition on existing forecasts.
They do not adjust for developing models on these cohorts.</small></p></section>
<p>Protein scores estimate six simultaneous ranks given five visible counts and 128 paired examples per person.
Division scores assess the chance of a split within two hours. Growth scores assess middle-dose combinations.
Citrate scores assess label distributions given the total amount labeled.</p>
<p>The growth field includes some methods using additional plate information. Search for <b>matched</b> under all
comparisons to see the comparable-input groups. Michigan combines citrate and isocitrate. The two Texas
series share a research program.</p>
<a href="systems_round964.csv">Download the table</a> · <a href="../docs/systems_round964_results.md">Read the analysis</a>
</main>
<script>
const [keys,values]=DATA_ROWS;
const reports=values.map(v=>Object.fromEntries(keys.map((k,i)=>[k,v[i]])));
const notes={
'Full field':'Each candidate faces the lowest error at each site. This view shows the primary sites and main schedules. No candidate led.',
'Public benchmarks':'Protein uses 590 public and conventional combinations. Division uses the better of TabDPT and TabICL with limited pilot context. These are narrower competitions.',
'Sampling effect':'Each standalone network faces its own natural and permuted sampling controls. The 964 results appear in study 965 and the 971 results in study 972.',
'All comparisons':'Includes controls, alternate schedules, sensitivity panels and earlier fields. Citrate uses the zero margin. Repeated rows can share the same forecasts.'};
const el=id=>document.getElementById(id);
let view='Full field',offset=0;
function show(){
  const q=el('search').value.trim().toLowerCase();
  const matches=reports.filter(r=>(view==='All comparisons'||r.view===view)&&(!el('task').value||el('task').value===r.task)&&
    (!q||[r.study,r.panel,r.comparison,r.nominee,r.winner,r.scope].join(' ').toLowerCase().includes(q)));
  el('note').textContent=notes[view];
  el('count').textContent=matches.length?(offset+1)+'–'+Math.min(matches.length,offset+50)+' of '+matches.length:'No matching rows';
  el('back').disabled=offset===0;
  el('next').disabled=offset+50>=matches.length;
  for(const button of el('views').children)button.setAttribute('aria-pressed',String(button.textContent===view));
  const body=el('rows');body.replaceChildren();
  for(const r of matches.slice(offset,offset+50)){
    const row=body.insertRow(),fmt=n=>(n>0?'+':'')+n.toPrecision(4);
    const interval=fmt(r.gain)+' ['+fmt(r.lower_gain)+', '+fmt(r.upper_gain)+'] '+Number((r.confidence*100).toFixed(3))+'%';
    for(const text of [r.study+' · '+r.task,r.panel,r.comparison,fmt(r.gain_percent)+'%',interval,r.error_metric,r.nominee,r.winner,r.scope,r.schedule+' · '+r.draws])
      row.insertCell().textContent=text;
    row.cells[3].className=r.lower_gain>0?'up':r.upper_gain<0?'down':'';
  }
  body.closest('.scroll').scrollTop=0;
}
for(const name of Object.keys(notes)){
  const b=document.createElement('button');b.textContent=name;el('views').append(b);
  b.onclick=()=>{view=name;offset=0;el('task').value='';el('search').value='';show()};
}
for(const id of ['search','task'])el(id).oninput=()=>{offset=0;show()};
el('next').onclick=()=>{offset+=50;show()};
el('back').onclick=()=>{offset-=50;show()};
show();
</script></html>"""


if __name__=='__main__':
    rows = sorted(comparisons(),key=lambda r:(r['task'],-r['study'],r['panel']))
    (ROOT/'systems_round964.csv').write_text(table(rows))
    (ROOT/'systems_round964.html').write_text(render(rows))
