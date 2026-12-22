"""Track historical score changes without changing any registered comparison."""
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/'results'
PINS = {
    973:'107b1d516816c650b4df971cb84e00a3cc9c30db5016f3ee843a95a0ac1c572e',
    983:'64302c591cca65da89647991d48cbc399a175f0a686fd3d78ad91c3bb76a0ecb',
    991:'fdd133f78ebe708a944167969090f23185fc7c22fc7b7232afa3e07a73437b7c',
    997:'6652d02d58db264c392a81e4ccee2c574bbb5db28567d11466e076fcd75fb16b',
    1003:'64cbd710d14ac4c90eb9c407e69cfe0d534e9f7a46ccb66b47ba304256b265eb',
    1008:'903b4a38e4c95cc6738c19d958205ac478c29760bca0ebf27eab6517cdfac7fd',
}
ROSTER = {
    'Division':('all','Brier','recording', ['Clemson20','Granada'],
                [976,978,981,986,987,994,995,996,1000,1001,1007,1010]),
    'Protein':('five visible','rank MSE','participant',
               ['Stanford','Berlin','Miami','Melbourne','CAVA','Immuno'],[973,983,991,997,1005]),
    'Growth':('date','MAE points','pair, line, date',['Pittsburgh','SRI'],[974,979,984,988,992,998,1003,1008]),
    'Citrate':('held donor','total variation','donor',['Michigan','Texas','Kidney'],[975,985,993,999,1004,1009]),
}
NUMERIC = ('nominee_error','best_rival_error','gain','gain_percent','confidence','lower_gain','upper_gain')


def check(rows):
    expected = {(task,panel,number) for task,(_,_,_,panels,studies) in ROSTER.items()
                for panel in panels for number in studies}
    for r in rows:
        key = r['task'],r['panel'],r['study']
        if key not in expected:
            raise ValueError(f'Unexpected comparison {key}')
        expected.remove(key)
        if (r['scope'],r['error_metric'],r['resampling_unit'])!=ROSTER[r['task']][:3]:
            raise ValueError(f'Different tasks at {key}')
        if not (all(math.isfinite(r[k]) for k in NUMERIC) and
                0<r['best_rival_error'] and r['nominee_error']>=0 and
                r['lower_gain']<=r['upper_gain'] and
                r['confidence']==(.99375 if key[0]=='Division' else .975) and
                abs(r['gain']-r['best_rival_error']+r['nominee_error'])<1.e-11 and
                abs(100*r['gain']/r['best_rival_error']-r['gain_percent'])<1.e-9):
            raise ValueError(f'Inconsistent metrics at {key}')
    if expected:
        raise ValueError(f'Missing comparisons {expected}')


def records():
    selected = []
    for tag,pin in PINS.items():
        raw = (ROOT/f'systems_round{tag}.csv').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(f'Changed source {tag}')
        for r in csv.DictReader(io.StringIO(raw.decode())):
            if (r['view'],r['panel_role'],r['schedule_role'])!=('Full field','primary','main'):
                continue
            row = {k:r[k] for k in ('view','task','panel','nominee','winner','scope','error_metric','resampling_unit')}
            row.update({k:float(r[k]) for k in NUMERIC},study=int(r['study']),source=tag)
            selected.append(row)
    check(selected)
    selected.sort(key=lambda r:r['study'])
    first,lowest = {},defaultdict(lambda:float('inf'))
    for r in selected:
        key = r['task'],r['panel']
        best = min(r['best_rival_error'],r['nominee_error'])
        first.setdefault(key,best)
        lowest[key] = min(best,lowest[key])
        r['progress'] = 100*(1.-lowest[key]/first[key])
    return selected


def render(rows):
    links = ' · '.join(f'<a href="systems_round{k}.html">Round {k}</a>' for k in PINS)
    payload = json.dumps(rows,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return PAGE.replace('@@LINKS@@',links).replace('@@ROWS@@',payload)


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual cell · Has prediction improved?</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 4% 60px;max-width:1320px;background:#faf9f5;color:#182f39;font:16px/1.48 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}a{color:#08665d}h1{font:normal clamp(32px,5vw,56px)/1.07 Georgia,serif;margin:14px 0}
h2{font-size:21px;margin:12px 0}header,section{margin-bottom:20px}p{margin:9px 0;max-width:91ch}small,footer,caption{color:#506372;font-size:14px}
nav,.pick{display:flex;align-items:center;gap:12px;flex-wrap:wrap}nav{justify-content:space-between;font-size:14px;border-bottom:1px solid #ced8d7;padding-bottom:12px}
.pick{margin:18px 0}button,select{font:inherit;border:1px solid #99aeac;border-radius:6px;background:#fff;padding:6px 13px;color:inherit;cursor:pointer}button[aria-pressed=true]{color:white;background:#105d58;border-color:#105d58}
button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #ae5612;outline-offset:3px}select{max-width:100%}#curves{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:16px}article{padding:14px 16px 7px;background:white;border:1px solid #d5dfdc;border-radius:8px}article div{display:flex;justify-content:space-between}article b{font-size:19px}strong{font-variant-numeric:tabular-nums}svg{display:block;width:100%;margin-top:5px;overflow:visible}
path{fill:none;stroke-width:2.5}svg text{font:12px system-ui;fill:#536b70}#grid{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%;text-align:right;background:white}th,td{padding:9px;border-bottom:1px solid #dde4e3;min-width:84px}th{background:#e8eeed;vertical-align:bottom}td:first-child,th:first-child{text-align:left}td:nth-child(3),td:nth-child(8){text-align:left;overflow-wrap:anywhere;min-width:130px;max-width:235px}caption{text-align:left;padding-bottom:8px}footer{margin-top:22px;border-top:1px solid #cbd9d9;padding-top:12px}.num{white-space:nowrap}label{font-weight:600}
@media(max-width:600px){body{padding:20px 14px}.pick{gap:7px}button{padding:6px 8px}select{width:100%}}
</style></head>
<body><nav><b>VIRTUAL HUMAN CELL &nbsp; / &nbsp; Studies 973–1010</b><span><a href="../docs/systems_round1003_results.md">Study report</a> · <a href="systems_progress1010.csv" download>Download comparison data</a></span></nav>
<header><h1>Has prediction improved?</h1>
<p>Track the best observed error and the model chosen before scoring in each historical study. Panels reuse experimental data. A lower record can come from a different method in each lab.</p></header>
<section><div class="pick" id="tasks" aria-label="Task" role="group"></div>
<div class="pick"><label for="metric">Show</label><select id="metric"><option value="progress">Best error reduction since the first test</option><option value="gain_percent">Nominated model vs strongest rival</option></select></div>
<p id="message" aria-live="polite"></p><div id="curves"></div></section>
<section><h2>Study results</h2><div class="pick"><label for="site">Panel</label><select id="site"></select></div>
<div id="grid" tabindex="0"><table><caption id="caption"></caption>
<thead><tr><th>Panel</th><th>Study</th><th>Nominated model</th><th>Model error</th><th>Rival error</th><th>Gain (%)</th><th>Absolute gain interval</th><th>Leading rival at the mean</th></tr></thead><tbody id="lines"></tbody></table></div></section>
<footer>Linked dashboards show all original controls, sensitivity checks and uncertainty schedules.<p>@@LINKS@@</p>
<p>The strongest rival is selected again in each paired draw. Intervals describe historical data with the models held fixed. They do not measure uncertainty in the trend or account for repeated model development. Texas lung and kidney share a research program. The Clemson wells share a plate. Some Granada movies may share wells.</p></footer>
<script>
const rows=@@ROWS@@;
const el=id=>document.getElementById(id);
const label=x=>({Clemson20:'Clemson 20×',Texas:'Texas lung',Kidney:'Texas kidney',Michigan:'Michigan brain',Immuno:'ImmunoMicrobiome'}[x]||x);
const name={Division:'Division',Citrate:'Citrate',Growth:'Growth',Protein:'Protein ranks'};
const unique=(xs,k)=>Array.from(new Set(xs.map(r=>r[k])));
const fmt=x=>Number(x.toPrecision(5)).toString();
const pct=x=>(x>0?'+':'')+(Math.abs(x)<0.0000001?'0':x.toFixed(Math.abs(x)<.01?5:3))+'%';
let current='Division';
function cell(tr,value,style=''){const td=tr.insertCell();td.textContent=value;td.className=style;return td}
function table(){
 const body=el('lines');body.replaceChildren();
 const subset=rows.filter(r=>r.task===current&&(!el('site').value||el('site').value===r.panel)).reverse();
 const first=subset[0];el('caption').textContent=first.error_metric+' · '+(100*first.confidence)+'% paired limits in original error units · Resampling by '+first.resampling_unit+'. Positive gains favor the nominated model.';
 for(const r of subset){
  const tr=body.insertRow();cell(tr,label(r.panel));const a=document.createElement('a');a.textContent=r.study;a.href='systems_round'+r.source+'.html';cell(tr,'').append(a);
  for(const k of ['nominee','nominee_error','best_rival_error']) cell(tr,k==='nominee'?r[k]:r[k].toPrecision(8));
  cell(tr,pct(r.gain_percent));cell(tr,'['+fmt(r.lower_gain)+', '+fmt(r.upper_gain)+']','num');cell(tr,r.winner)
 }
}
function refresh(change){
 const metric=el('metric').value, best=metric==='progress', set=rows.filter(r=>r.task===current);
 for(const b of el('tasks').children)b.setAttribute('aria-pressed',String(b.value===current));
 el('message').textContent=best?'Each chart starts at the first displayed study for that task. A rising line means a lower historical error. Each point includes all earlier results in this view.':'Positive values favor the nominated model. The strongest rival can change by study and panel. The table shows paired uncertainty.';
 el('curves').replaceChildren();if(change)el('site').replaceChildren(new Option('All panels',''));
 const values=set.map(r=>r[metric]),lo=Math.min(0,...values),hi=Math.max(0,...values)||(lo===0?.01:0);
 const y=v=>22+94*(hi-v)/(hi-lo),line=v=>'<line x1="67" x2="351" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#cfdbd9"/>';
 for(const panel of unique(set,'panel')){
  const obs=set.filter(r=>r.panel===panel);
  if(change)el('site').add(new Option(label(panel),panel));
  const card=document.createElement('article'),title=document.createElement('div'),lab=document.createElement('b'),score=document.createElement('strong');
  lab.textContent=label(panel);score.textContent=pct(obs.at(-1)[metric]);title.append(lab,score);card.append(title);
  const x=i=>67+i*284/(obs.length-1);
  const shape=obs.map((r,i)=>(i?'L':'M')+x(i)+' '+y(r[metric])).join(' ');
  const color=best?'#117269':'#a34f26';score.style.color=color;
  let chart='<svg role="img" viewBox="0 0 372 148"><title>'+label(panel)+' from study '+obs[0].study+' to '+obs.at(-1).study+'</title>';
  for(const v of [hi,lo])chart+=line(v)+'<text x="60" y="'+(y(v)+4)+'" text-anchor="end">'+v.toFixed(hi-lo<.1?3:2)+'%</text>';
  chart+='<path stroke="'+color+'" d="'+shape+'"/>';
  obs.forEach((r,i)=>{chart+='<circle cx="'+x(i)+'" cy="'+y(r[metric])+'" r="4" fill="'+color+'"><title>Study '+r.study+' · '+pct(r[metric])+'</title></circle>';
   if(obs.length<9||i%2===0&&i!==obs.length-2||i===obs.length-1)chart+='<text x="'+x(i)+'" y="139" text-anchor="middle" style="font-size:10px">'+r.study+'</text>'});
  card.insertAdjacentHTML('beforeend',chart+'</svg>');el('curves').append(card)
 }
 table()
}
for(const [k,n] of Object.entries(name)){const b=document.createElement('button');b.value=k;b.textContent=n;b.onclick=()=>{current=k;refresh(true)};el('tasks').append(b)}
el('metric').onchange=()=>refresh(false);el('site').onchange=table;refresh(true);
</script></body></html>'''


if __name__=='__main__':
    rows = records()
    with (ROOT/'systems_progress1010.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT/'systems_progress1010.html').open('x') as out:
        out.write(render(rows))
