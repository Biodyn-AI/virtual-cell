"""An offline view of the independent, historical and original four-task comparisons."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]/'results'


def render():
    with (ROOT/'repeat_percentile_confirmation_scores.csv').open() as stream:
        scores = {(r['site'],r['endpoint']):r for r in csv.DictReader(stream)}
    series = []
    for site in ('UCSF','NIH'):
        row = dict(site=site)
        for key,label in [('public','public_combined'),('full','field')]:
            values = scores[site,label]
            row[key] = [float(values[k]) for k in ('gain_pct','lower_pct_97_5','upper_pct_97_5')]
        series.append(row)
    report = json.loads((ROOT/'systems_protein_competitors_summary.json').read_bytes())
    for site,benchmarks in report['sites'].items():
        row = dict(site=site)
        for key,values in benchmarks.items():
            row[key] = [values['gain'][1],*(r[1] for r in values['intervals']['97.5'])]
        series.append(row)
    original = json.loads((ROOT/'systems_polysome_programs_original.json').read_bytes())
    units = {'Growth':1,'Protein':1,'Division':1.e6,'Citrate':1.e3}
    table = []
    for name,r in original['comparisons'].items():
        scale = units[name.split()[0]]
        label = name.replace('with_pairs','with pairs').replace('FredHutch','Fred Hutch').replace('Clemson20','Clemson 20×')
        lo,hi = r['interval99_375']
        table.append(f'<tr data-evidence><th>{label}</th><td>{r["relative_percent"]:+.2f}%</td>'
                     f'<td>{scale*r["gain"]:+.6g}</td><td>[{lo*scale:+.5g}, {hi*scale:+.5g}]</td></tr>')
    return PAGE.replace('ORIGINAL_ROWS','\n'.join(table)).replace('SERIES_JSON',json.dumps(series))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual cell · How much do the forecasts help?</title>
<style>
*{box-sizing:border-box}body{background:#f6f5f0;color:#163338;font:16px/1.48 system-ui,sans-serif;margin:0}
main{width:min(980px,94%);margin:2.5rem auto}header{border-top:5px solid #163338;padding-top:1.2rem}
small{font-size:.77rem;letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:#146957}
h1{font:500 clamp(2.1rem,5vw,3.3rem)/1.07 Georgia,serif;letter-spacing:-.03em;margin:.9rem 0}
h2{font-size:1.33rem;line-height:1.25;margin:.2rem 0 .45rem}p{margin:.5rem 0;max-width:83ch}
section,details{margin:1rem 0;background:white;border:1px solid #d5dfda;border-radius:12px;padding:1.4rem}
nav{display:flex;gap:.45rem;flex-wrap:wrap;margin:1.25rem 0 .75rem}
button,summary{font:inherit;cursor:pointer}button{border:1px solid #bdcbc6;background:#fff;border-radius:7px;padding:.5rem .85rem;color:inherit}
button[aria-pressed=true]{color:white;background:#144c50;border-color:#144c50}
summary{font-weight:690}button:focus-visible,summary:focus-visible{outline:3px solid #d89536;outline-offset:2px}
.row{display:grid;grid-template-columns:110px 1fr 240px;gap:12px;align-items:center;padding:9px 0}
.chart{margin-top:.65rem}.row+.row{border-top:1px solid #edf0ea}
.track{height:20px;position:relative;background:linear-gradient(#dae2de,#dae2de) center/100% 1px no-repeat}
.track:before{content:'';position:absolute;left:var(--zero);top:-4px;bottom:-4px;border-left:1px dashed #495e62}
.bar,.dot{position:absolute;background:currentColor;top:50%;border-radius:8px;transform:translateY(-50%);height:4px}
.dot{width:12px;height:12px;transform:translate(-50%,-50%);border:1px solid white}
.good{color:#08705b}.bad{color:#a03920}.near{color:#536970}output,td{font-variant-numeric:tabular-nums;text-align:right}
output{font-size:.94rem}.note{font-size:.9rem;color:#445b60}.label{font-weight:600}
table{width:100%;border-collapse:collapse;font-size:.92rem;margin:1rem 0}td,th{padding:.44rem .25rem;border-bottom:1px solid #e1e6e1;text-align:right}
th:first-child{text-align:left}.scroll{overflow-x:auto}footer{margin:1rem 0;font-size:.9rem}
@media(max-width:680px){main{margin:1rem auto}section,details{padding:.9rem}.row{grid-template-columns:1fr auto;gap:6px}
.track{grid-row:2;grid-column:1/-1}.label,output{font-size:.82rem}nav{gap:.3rem}button{font-size:.88rem;padding:.45rem}}
@media(max-width:380px){.row{display:block}.label,output{display:block;text-align:left}.track{margin:.4rem 0}}
</style>
<main><header><small>Virtual human cell &nbsp; / &nbsp; 19 December 2026</small>
<h1>How much do the forecasts help?</h1>
<p>Our strongest replicated gain is in estimating missing protein measurements. The same algorithm beat public and conventional combinations in two independent blood datasets. Earlier specialist combinations still led at both sites.</p></header>
<section><h2>Six missing proteins in blood cells</h2>
<p>Each person supplies 128 fully measured cells. For the other cells we estimate where each protein ranks within that person. The chart shows the percentage reduction in mean squared rank error.</p>
<nav aria-label="Choose a comparison">
<button data-key="full" aria-pressed="true">Strongest overall</button>
<button data-key="public" aria-pressed="false">Public and conventional</button>
<button data-key="constant" aria-pressed="false">Constant rank</button>
<button data-key="adaptive_joint" aria-pressed="false">Previous predictor</button></nav>
<div aria-live="polite">
<p id="reading"></p>
<p class="note">Positive values favor our predictor. The dashed line marks zero. Each dot shows the estimate and each line its paired 97.5% interval. The scale changes with the comparison.</p>
<div id="independent"><h3>Independent test · 43 people</h3>
<p class="note">Study 333 used six visible markers and one frozen fit. Both sites were new to the test.</p><div id="replication" class="chart"></div></div>
<h3>Historical development · 140 people</h3>
<p class="note">Studies 960 and 963 used five visible markers. We fitted the same procedure three times, each time excluding the two cohorts being evaluated. These cohorts and inputs differ from study 333.</p>
<div id="history" class="chart"></div></div>
<p class="note">Intervals resample people within each site conditional on the fitted forecasts. The strongest comparator is selected again on each draw. These results do not measure treatment response.</p></section>
<details><summary>Why the new training rule fell short</summary>
<p>We trained with two different samples of a person's reference cells. On 89,403 historical queries, penalizing inconsistent corrections reduced disagreement by 35–37%. This source accounted for less than 0.5% of the original error. The average prediction shifted further from the truth. Error rose by 0.42–2.50% against the matched training control.</p>
<p>When included in the combined predictor, the new estimate received 0–1.74% of the direct weight. No site showed a clear improvement over the previous combined model.</p></details>
<details><summary>Does one earlier method beat us in both labs?</summary>
<p>Yes, on each historical pair. Of 83,426 older alternatives, 12 led at Stanford and Berlin through every participant omission. The corresponding counts were 362 at Miami and Melbourne, and 23 at CAVA and Immuno. None retained a lead through every omission across all six sites. These are retrospective comparisons.</p></details>
<details><summary>Original four tasks · all ten comparisons</summary>
<p>None of the four frozen approaches beat its strongest competitor at both sites. The last two rows expand the citrate comparison on the same samples. Positive values favor our predictor.</p>
<div class="scroll"><table><thead><tr><th>Task and site</th><th>Reduction</th><th>Absolute gain</th><th>99.375% interval on gain</th></tr></thead>
<tbody>ORIGINAL_ROWS</tbody></table></div>
<p class="note">Growth uses percentage points. Protein uses integrated squared distribution error across seven proteins. Division uses millionths of squared probability error. Citrate uses thousandths of total variation. Intervals use these absolute units. Compare gains within a task only.</p></details>
<footer>Study 333 used 2,852 public and conventional competitors and 112,302 overall. Study 960 used 590 and 94,375. The historical chart uses the separate 16,384 participant resamples of study 963. The four tasks use the original 14 December scorecards. These task-specific predictors do not validate the whole-cell simulator.</footer>
</main>
<script type="application/json" id="series">SERIES_JSON</script>
<script>
const rows=JSON.parse(document.getElementById('series').textContent);
const settings={
 full:[-0.60,0.10,3,'Earlier specialists lead at every site. This includes combinations of our own previous methods.'],
 public:[-0.25,3.2,2,'Our error was 1.60% lower at UCSF and 2.31% lower at NIH. The historical estimates also beat this group at every site.'],
 constant:[-2,40,2,'A constant gives every cell the middle rank. The combined predictor reduced that error by 13.54–35.53% across the six historical cohorts.'],
 adaptive_joint:[-0.012,0.012,4,'The previous predictor tied the new approach at the first two sites. Every interval includes zero.']
};
function draw(key) {
 const [low,high,digits,caption]=settings[key];
 const percent=x=>100*(x-low)/(high-low)+'%';
 const format=x=>Math.abs(x)<0.5*10**(-digits)?'0':(x>0?'+':'−')+Math.abs(x).toFixed(digits);
 document.getElementById('reading').textContent=caption;
 document.getElementById('independent').hidden=!rows[0][key];
 for(const button of document.querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.dataset.key===key));
 for(const [id,cohorts] of [['replication',rows.slice(0,2)],['history',rows.slice(2)]]){
  const area=document.getElementById(id);
  area.replaceChildren();
  for(const entry of cohorts){
   if(!entry[key])continue;
   const [estimate,a,b]=entry[key],row=document.createElement('div');
   row.className='row '+(a>0?'good':b<0?'bad':'near');
   row.innerHTML='<span class="label"></span><div aria-hidden="true" class="track"><i class="bar"></i><b class="dot"></b></div><output></output>';
   row.firstChild.textContent=entry.site;
   row.style.setProperty('--zero',percent(0));
   row.querySelector('.bar').style.cssText='left:'+percent(a)+';width:'+(100*(b-a)/(high-low))+'%';
   row.querySelector('.dot').style.left=percent(estimate);
   row.lastChild.textContent=format(estimate)+'% ['+format(a)+', '+format(b)+']';
   area.append(row);
  }
 }
}
for(const button of document.querySelectorAll('button'))button.addEventListener('click',()=>draw(button.dataset.key));
draw('full');
</script></html>"""


if __name__=='__main__':
    with (ROOT/'systems_protein_competitors_report.html').open('x') as out:
        print(render(),file=out)
