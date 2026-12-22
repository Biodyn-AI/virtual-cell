"""Offline comparison viewer for the 949 and 954 scorecards."""
import csv
import json
from scripts.systems_round930 import ROOT


def encode(rows):
    return json.dumps(rows,separators=(',',':')).replace('<',r'\u003c')


def render():
    rows = []
    for study in (949,954):
        with (ROOT/f'systems_round{study}.csv').open() as f:
            rows.extend(csv.DictReader(f))
    return PAGE.replace('DATA_ROWS',encode(rows))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Virtual cell · Historical forecast comparisons</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f4ef;color:#172e37;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;padding:3rem 5%;margin:auto}header{border-top:5px solid #163e46;padding-top:1.2rem}
.kicker{font-size:.77rem;letter-spacing:.13em;font-weight:700;color:#116658}h1{font:500 clamp(2.1rem,5vw,3.55rem)/1.07 Georgia,serif;letter-spacing:-.03em;margin:1.1rem 0}
h2{font-size:1.35rem;margin:0 0 .4rem}p{max-width:82ch;margin:.4rem 0 1rem}
section{padding:1.5rem;background:white;border:1px solid #d5dfda;border-radius:12px;margin:1.4rem 0}
nav,.pick{display:flex;flex-wrap:wrap;gap:.55rem}nav{margin:1.25rem 0 0}
button,select{border:1px solid #b5c8c0;background:white;font:inherit;border-radius:7px;padding:.52rem .8rem;color:inherit;cursor:pointer;max-width:100%}
button[aria-pressed=true]{background:#154c50;color:white;border-color:#154c50}
label{font-size:.8rem;color:#415857;flex:1;min-width:min(100%,205px)}select{display:block;color:#193e42;font-size:.95rem;width:100%;margin-top:.25rem}
small,footer,aside{display:block;font-size:.85rem;color:#516568;overflow-wrap:anywhere}#finding{max-width:88ch;min-height:3em}
#out{margin:1.2rem 0;font-variant-numeric:tabular-nums}.line{display:grid;grid-template-columns:1.1fr 1.65fr 1fr;gap:14px;align-items:center;padding:1rem 0;border-top:1px solid #dae2dc}
.line>div{min-width:0;overflow-wrap:anywhere}.axis{height:20px;position:relative;background:#eff2ed;border-radius:4px}
.axis:before{content:'';position:absolute;left:50%;height:100%;width:1px;background:#172e37}
.bar{position:absolute;height:8px;top:6px;border-radius:2px}.num{font-size:1.15rem;letter-spacing:-.02em}
em{display:block;font-style:normal;font-size:.78rem;color:#53656a}#metric{font-size:.91rem;color:#425a5e;margin-top:1.3rem}
aside{padding:1rem 0 0;border-top:1px solid #d5dfda}footer{margin-top:1.25rem}
@media(max-width:670px){main{padding:1.25rem 4%}section{padding:1rem}.line{grid-template-columns:1fr 1fr}.graph{grid-row:2;grid-column:1/-1}.pick{gap:.65rem}button{font-size:.93rem}.num{text-align:right}}
</style>
<main><header><div class="kicker">VIRTUAL CELL &nbsp; / &nbsp; 19 DEC 2026 &nbsp; / &nbsp; HISTORICAL DATA</div>
<h1>Where did prediction improve?</h1>
<p>Our clearest gain came from estimating citrate label distributions. Across four tasks, the strongest specialists still led every new candidate. Explore both rounds and switch the benchmark to see how the conclusion changes.</p></header>
<nav aria-label="Prediction task"></nav>
<section><h2 id="heading"></h2><p id="finding"></p>
<div class="pick"><label>Candidate<select id="round"></select></label><label>Compare with<select id="rival"></select></label>
<label>Evaluation panel<select id="scope"></select></label></div>
<div id="metric"></div><div id="out" aria-live="polite"></div><aside id="note"></aside></section>
<footer>208 comparisons from studies 949–957. Repeated panels and control groups share observations.
Intervals account for the original resampling design, conditional on fitted estimates. The studies reuse development data.
This report covers task-specific predictors. It does not evaluate the complete mechanistic simulation.</footer></main>
<script type="application/json" id="scores">DATA_ROWS</script>
<script>
const $=id=>document.getElementById(id), rows=JSON.parse($('scores').textContent)
const tasks={
Citrate:['Citrate label distribution','Study 950 reduced error in Michigan and Texas kidney compared with 945. The two Texas samples come from the same research program.','previous nominee'],
Division:['Cell division within two hours','Both candidates beat the two public models. Their training contexts differed. Stronger specialist methods led, and equal alert counts erased most detection gains. Clemson contributed both magnifications.','all'],
Growth:['Growth at a held drug dose','The simple NCI rule was easier to beat than combinations of historical models. Compare matched training inputs to isolate the extra value of the dose grid.','all'],
CD4:['CD4 rank within each person','The added training markers helped inconsistently. Each transfer fit held out two sites together. The public and conventional group excludes stronger project specialists.','public and conventional']}
const captions={'all':'Strongest available','previous field':'Strongest earlier field','previous nominee':'Previous candidate',
'public':'Two public models','matched':'Matched inputs','NCI':'Simple NCI rule','individuals':'Best individual',
'public and conventional':'Public and conventional','without nominee mixtures':'Exclude own mixtures'}
const views={full:'All observations',all:'All decisions',resolved:'Resolved tracks',date:'By date',experiment:'By experiment',single:'Single line',multiple:'Multiple lines'}
let task
function options(key,items,labels,selected){
 const box=$(key)
 box.replaceChildren(...Array.from(new Set(items),value=>new Option(labels[value]||value,value)))
 if(items.includes(selected))box.value=selected
}
function activate(key){
 task=key
 for(const btn of document.querySelectorAll('button'))btn.setAttribute('aria-pressed',btn.textContent===key)
 $('heading').textContent=tasks[key][0]
 $('finding').textContent=tasks[key][1]
 const subset=rows.filter(r=>r.task===key)
 options('round',subset.map(r=>r.study),Object.fromEntries(subset.map(r=>[r.study,r.study+' · '+r.nominee])))
 options('scope',subset.map(r=>r.scope),views)
 rivals(tasks[key][2])
}
function rivals(current){
 const groups=rows.filter(r=>r.study===$('round').value).map(r=>r.pool)
 options('rival',groups,captions,current)
 draw()
}
function item(tag,parent,text,cls){
 const node=document.createElement(tag)
 node.textContent=text
 if(cls)node.className=cls
 parent.append(node)
 return node
}
const val=n=>Number(n).toPrecision(4).replace('-','−')
function draw(){
 const chosen=rows.filter(r=>r.study===$('round').value&&r.scope===$('scope').value&&r.pool===$('rival').value)
 const first=chosen[0],lim=Math.max(.001,...chosen.map(r=>Math.abs(+r.gain_percent)))
 $('metric').textContent='Error reduction · '+first.error_metric+' · left is worse, right is better · scale ±'+lim.toPrecision(3)+'%'
 const out=$('out')
 out.replaceChildren()
 for(const r of chosen){
  const gain=+r.gain_percent,colour=gain>0?'#006c59':'#a44927',width=Math.abs(gain)/lim*50
  const line=item('div',out,'','line'),title=item('div',line,'')
  item('strong',title,r.panel)
  item('small',title,'vs '+r.winner)
  const graph=item('div',line,'','graph'),axis=item('div',graph,'','axis')
  const bar=item('div',axis,'','bar')
  Object.assign(bar.style,{left:(gain>0?50:50-width)+'%',width:width+'%',background:colour})
  item('small',graph,'Error '+val(r.nominee_error)+' vs '+val(r.best_rival_error))
  const num=item('div',line,'','num')
  item('strong',num,(gain>0?'+':'')+gain.toFixed(3).replace('-','−')+'%').style.color=colour
  item('em',num,'Δ '+val(r.gain)+' ['+val(r.lower_gain)+', '+val(r.upper_gain)+']')
 }
 $('note').textContent='Bars show relative reductions in error. Δ and its '+Number((+first.confidence*100).toFixed(4))+'% paired interval use the original error units. An interval crossing zero leaves the direction uncertain. Resampling unit · '+first.resampling_unit+'.'
}
for(const key of Object.keys(tasks)){
 const btn=item('button',document.querySelector('nav'),key)
 btn.onclick=()=>activate(key)
}
$('round').onchange=()=>rivals($('rival').value)
$('rival').onchange=$('scope').onchange=draw
activate('Citrate')
</script></html>"""


if __name__=='__main__':
    path = ROOT/'systems_common_methods_report.html'
    content = render()
    if path.exists():
        if path.read_text()!=content:
            raise ValueError('Historical report changed')
    else:
        with path.open('x') as out:
            out.write(content)
    print(path)
