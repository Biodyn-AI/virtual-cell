"""Portable, paired error contrasts from historical assessments in studies 973–981."""
import csv
import gzip
import hashlib
import io
import json

from scripts.systems_round930 import ROOT, row
from scripts.systems_round964 import PAGE, table


PINS = {
    'protein_crossfit_scores.json.gz': '1827fd0588da759e8a8622b49ba06ee122107c7b7d21341989ebf637435fdd6e',
    'growth_consensus_scores.json': 'd1b808ac64bc2228e4e304f75049ad4477c6bbed8719ef6ca7b9fa838ee33f7a',
    'growth_consensus_linked_scores.json': '777da14a9b87f089a78d2e1177e6608feefb6430c17e4ad4eeeb103dd597aee1',
    'growth_coverage_scores.json': 'd7c2912e7fc37b78803f926cdbeafc25986316e7261f0437d87824aad779f04b',
    'citrate_latent_summary.csv.gz': '6bc9830f3010ff3b371cfc97003cd5fa18e244c973680e8a936ed1fadf62451f',
    'division_cardinality_scores.json': 'ec8b7029d01e5ae8d6b98e2fb490c0348a0361c9be70e73aaf008cdb80b26433',
    'division_trust_scores.json': '7393b059d2a9c1bcefa33dc518d37b57e14632544bfd26603eb11ab9390576d4',
    'division_memory_scores.json': '24c8011765b7de6d807c74b6bdad17335d78296b96ee4dc33c6191c9bc6d2b03',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    if '.csv' in name:
        return csv.DictReader(io.StringIO(raw.decode()))
    return json.loads(raw)


def comparison(study, nominee, key, kind, primary, schedule, main, draws, selection,
               task, site, scope, error, unit, loss, rival, gain, percent, winner, limits):
    # The dashboard always shows the strongest expanded field first. In citrate,
    # the separate registered field excludes mixtures containing the candidate.
    level = '99375' if task=='Division' and key=='full' else '975'
    view = kind if kind in ('Full field','Public benchmarks','Without own mixtures',
                            'Comparable inputs','Controls','Previous field') else 'All comparisons'
    if not main:
        view = 'Other schedules'
    elif not primary:
        view = 'Sensitivity' if kind=='Full field' else 'All comparisons'
    record = row(task,site,scope,error,unit,float('0.'+level),loss,rival,gain,percent,limits[level],winner)
    bands = {side+k:bounds[i] for k,bounds in limits.items() for i,side in enumerate(('lower','upper'))}
    return dict(study=study,nominee=nominee,comparison=key,kind=kind,view=view,
                panel_role='primary' if primary else 'sensitivity',selection=selection,
                schedule=schedule,schedule_role='main' if main else 'alternate',draws=draws,
                **record,**bands)


def comparisons():
    protein = source('protein_crossfit_scores.json.gz')
    for site,contrasts in protein['sites'].items():
        for key,s in contrasts.items():
            nominee = key.removeprefix('previous/') if key.startswith('previous/') else 'crossfit973'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field'}.get(key)
            if key.startswith('crossfit973/'):
                kind = 'Controls'
            if key.startswith('previous/'):
                kind = 'Previous field'
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            for draws,ci in s['absolute'].items():
                yield comparison(973,nominee,key,kind or selection,True,'participant bootstrap',
                                 draws=='65536',int(draws),selection,'Protein',site,'five visible',
                                 'rank MSE','participant',s['loss'],s['rival'],s['gain'],s['percent'],
                                 s['winner'],{k.replace('.',''):v for k,v in ci.items()})

    for name in ('consensus','consensus_linked','coverage'):
        growth = source('growth_'+name+'_scores.json')
        study = growth['study']
        nominee = 'coverage979' if study==979 else 'consensus'+str(study)
        for code,panel in growth['panels'].items():
            site,scope = code.split('_')
            unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
            for key,s in panel['groups'].items():
                selection = 'fixed' if 'fixed_ci' in s else 'reselected'
                kind = {'all':'Full field','previous':'Previous field','controls':'Controls',
                        'matched':'Comparable inputs','new_matched':'Comparable inputs'}.get(key)
                if not kind and key.endswith('_matched'):
                    kind = 'Earlier comparable inputs'
                if key=='coverage' or key.endswith(str(study)):
                    kind = 'Controls'
                for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                    if interval not in s:
                        continue
                    yield comparison(study,nominee,key,kind or selection,
                                     study!='974L' and scope=='date','crossed '+interval,interval=='ci',
                                     panel[draws],selection,'Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],
                                     scope,'MAE points',unit,panel['mae'],s['mae'],s['gain'],s['pct'],
                                     s['winner'],{k[2:]:v for k,v in s[interval].items()})

    for s in source('citrate_latent_summary.csv.gz'):
        if float(s['margin']):  # A nonzero margin changes the estimand.
            continue
        key = s['comparison']
        kind = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
                'controls':'Controls'}.get(key)
        if key.startswith('latent975/'):
            kind = 'Controls'
        selection = 'fixed' if int(s['competitors'])==1 else 'reselected'
        yield comparison(975,'latent975',key,kind or selection,True,'donor '+s['method'],
                         s['draws']=='65536',int(s['draws']),selection,'Citrate',s['site'],
                         'held donor','total variation','donor',
                         *[float(s[k]) for k in ('loss','rival_loss','gain','gain_pct')],s['winner'],
                         {k:[float(s['lower'+k]),float(s['upper'+k])] for k in ('95','975','99375')})

    for name,nominee,previous in [('cardinality','cardinality_joint','history966'),
                                   ('memory','memory_joint','history976'),
                                   ('trust','trust_cell','history978')]:
        division = source('division_'+name+'_scores.json')
        for site,scopes in division['panels'].items():
            for scope,panel in scopes.items():
                for key,s in panel['comparisons'].items():
                    group = key in ('full','public','singles','local','original') or (key.startswith('history') and key[7:].isdigit())
                    selection = 'reselected' if group else 'fixed'
                    kind = {'full':'Full field','public':'Public benchmarks','assignment':'Controls',
                            previous:'Previous field'}.get(key)
                    if key.startswith(name+'_'):
                        kind = 'Controls'
                    schedule = 'exact recordings' if site.startswith('Clemson') else 'recording bootstrap'
                    yield comparison(division['study'],nominee,key,kind or selection,
                                     site!='Clemson10' and scope=='all',schedule,True,panel['draws'],
                                     selection,'Division',site,scope,'Brier','recording',panel['nominee'],
                                     s['brier'],s['gain'],s['pct'],s['winner'],s['absolute'])


def render(rows):
    # Reuse the earlier table style. Embed every row as numbers so the page works offline.
    style = PAGE.split('<style>')[1].split('</style>')[0]
    keys = list(rows[0])
    payload = json.dumps([keys,[[r[k] for k in keys] for r in rows]],separators=(',',':'),allow_nan=False)
    primary = [r for r in rows if r['view']=='Full field']
    lead = sum(r['gain']>0 for r in primary)
    adverse = sum(r['upper_gain']<0 for r in primary)
    page = REPORT.replace('TABLE_STYLE',style).replace('TOTAL_TESTS',str(len(primary)))
    page = page.replace('LEADS',str(lead)).replace('ADVERSE',str(adverse))
    for task in ('Protein','Division'):
        pct = [r['gain_percent'] for r in rows if r['task']==task and r['view']=='Public benchmarks']
        page = page.replace(task.upper()+'_GAINS',f'{min(pct):.2f}–{max(pct):.2f}%')
    return page.replace('DATA_ROWS',payload.replace('<',r'\u003c'))


REPORT = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual cell | The effect of benchmark choice</title>
<style>TABLE_STYLE
td:nth-child(4),td:nth-child(5),td:nth-child(6){font-variant-numeric:tabular-nums}
td:nth-child(4){font-weight:650}td small{display:block}#note{min-height:3em}</style>
<main><small>VIRTUAL HUMAN CELL &nbsp; / &nbsp; 19 DEC 2026 &nbsp; / &nbsp; STUDIES 973–981</small>
<h1>Which benchmarks did we beat?</h1>
<p>Against a narrower set of public benchmarks, protein rank errors fell <b>PROTEIN_GAINS</b>
and division errors fell <b>DIVISION_GAINS</b>. Against the strongest full-field competitors,
the nominees led in <b>LEADS of TOTAL_TESTS</b> primary panel comparisons.
The designated intervals favored rivals in <b>ADVERSE of TOTAL_TESTS</b>. These are historical tests on reused cohorts.</p>
<p>The exception was Pittsburgh in study 979. The growth forecast reduced error by 1.40%
against the previous field and had 0.10% more error against the expanded field.
Both paired 97.5% intervals covered zero.</p>
<section><h2>Paired error comparisons</h2>
<nav id="views" aria-label="Comparison set"></nav><p id="note"></p>
<div class="controls"><label>Task <select id="task"><option value="">All tasks</option><option>Protein</option>
<option>Growth</option><option>Citrate</option><option>Division</option></select></label>
<label>Study <select id="study"><option value="">All studies</option></select></label>
<input aria-label="Search rows" id="search" placeholder="Site, method or study">
<label>Limits <select id="band"><option value="">Designated</option><option value="95">95%</option>
<option value="975">97.5%</option><option value="99375">99.375%</option></select></label>
<button id="back">Previous</button><span id="count" aria-live="polite"></span><button id="next">Next</button></div>
<div class="scroll"><table><thead><tr><th>Study &amp; task</th><th>Panel</th><th>Comparison</th>
<th>Error reduction</th><th>Gain and paired limits</th><th>Error unit</th><th>Candidate</th>
<th>Rival</th><th>Resampling</th></tr></thead><tbody id="rows"></tbody></table></div>
<p><small>Gain is rival error minus candidate error. Positive values favor the candidate.
The percentage uses the rival error as its denominator. Paired limits use the original error unit.
Green and rust highlight intervals above and below zero. The designated level is 99.375% for
full division comparisons and 97.5% otherwise. Switching levels leaves the recorded tests unchanged.</small></p>
</section>
<h2>How to read these tests</h2>
<p>Protein predicts six simultaneous ranks from five visible counts and 128 paired examples per person.
Division predicts a recorded split within two hours. Growth predicts middle-dose combinations.
Citrate predicts label distributions given the total amount labeled.</p>
<p>The three division methods share recordings. Clemson panels share a laboratory.
Both growth studies reuse sites and cell lines. Michigan combines citrate and isocitrate.
The Texas lung panel (Texas) and kidney panel (Kidney) share a research program. Counting rows overstates the number of independent tests.</p>
<p>Each resample reselects the leader for group comparisons and retains the named rival for fixed comparisons.
Winner reselection can shift the limits enough to leave the original estimate outside the interval,
as in Michigan. Limits condition on existing forecasts and omit uncertainty from earlier model development.
Only zero-margin citrate differences appear here. See the analysis for the full advancement criteria.</p>
<a href="systems_round973.csv">Download CSV</a> · <a href="../docs/systems_round973_results.md">Read the analysis</a>
</main><script>
const [keys,values]=DATA_ROWS;
const reports=values.map(v=>Object.fromEntries(keys.map((k,i)=>[k,v[i]])));
const notes={
'Full field':'Compare each nominee with every eligible rival at the primary sites. This includes mixtures containing the candidate in protein and citrate. Some growth alternatives use extra plate information.',
'Public benchmarks':'Protein faces 590 public and conventional forecasts, including mixtures. Division faces the better of TabDPT and TabICL with limited pilot context. Earlier specialists also beat these benchmarks.',
'Comparable inputs':'Growth only. The matched group has access to the full historical grids. The new_matched group limits this to new controls and their pairs. These groups target comparable information access across methods.',
'Without own mixtures':'Exclude every mixture containing the candidate. The citrate field here is the registered comparison for advancement. The expanded field retains all such mixtures.',
'Previous field':'Compare nominees with the prior competition. Protein also includes each control against the prior field, and repeats the nominee in that series. Check the candidate column.',
'Controls':'Compare the proposed methods with their own variants or controls at the primary sites. The division assignment control randomizes the ordering within each image.',
'Sensitivity':'Full fields for alternative panels, including growth design 974L, which reuses the same sites. Resolved division rows exclude interrupted tracks.',
'Other schedules':'Alternate participant and donor draws, exact Michigan support and longer draws for fixed growth comparisons. Draw counts exclude empty samples.',
'All comparisons':'Includes earlier fields, individual rivals, controls and all schedules. Some historical protein alternatives have extra calibration information.'};
const el=id=>document.getElementById(id);
for(const id of [...new Set(reports.map(r=>String(r.study)))].sort()){
  const entry=document.createElement('option');entry.value=id;entry.textContent=id;el('study').append(entry);
}
let view='Full field',offset=0;
function show(){
  const q=el('search').value.trim().toLowerCase(),band=el('band').value;
  const matches=reports.filter(r=>(view==='All comparisons'||r.view===view)&&(!el('task').value||el('task').value===r.task)&&
    (!el('study').value||el('study').value===String(r.study))&&
    (!q||[r.study,r.panel,r.comparison,r.nominee,r.winner,r.scope,r.kind,r.panel_role,r.schedule].join(' ').toLowerCase().includes(q)));
  el('note').textContent=notes[view];
  el('count').textContent=matches.length?(offset+1)+'–'+Math.min(matches.length,offset+50)+' of '+matches.length:'No matching rows';
  el('back').disabled=offset===0;
  el('next').disabled=offset+50>=matches.length;
  for(const button of el('views').children)button.setAttribute('aria-pressed',String(button.textContent===view));
  const body=el('rows');body.replaceChildren();
  for(const r of matches.slice(offset,offset+50)){
    const row=body.insertRow(),fmt=n=>(n>0?'+':'')+n.toPrecision(4);
    const level=band||(r.confidence===.99375?'99375':'975'),lo=r['lower'+level],hi=r['upper'+level];
    const interval=fmt(r.gain)+' ['+fmt(lo)+', '+fmt(hi)+']';
    const cell=(value,label)=>{const td=row.insertCell();td.textContent=value;
      if(label){const extra=document.createElement('small');extra.textContent=label;td.append(extra)}return td};
    cell(r.study+' · '+r.task,r.panel_role);cell(r.panel,r.scope);cell(r.comparison,r.selection);
    cell(fmt(r.gain_percent)+'%').className=lo>0?'up':hi<0?'down':'';
    cell(interval,{'95':'95%','975':'97.5%','99375':'99.375%'}[level]);cell(r.error_metric);
    cell(r.nominee,r.nominee_error.toPrecision(6));cell(r.winner,r.best_rival_error.toPrecision(6));
    cell(r.resampling_unit,r.schedule+' · '+r.draws);
  }
  body.closest('.scroll').scrollTop=0;
}
for(const name of Object.keys(notes)){
  const b=document.createElement('button');b.textContent=name;el('views').append(b);
  b.onclick=()=>{view=name;offset=0;el('task').value='';el('study').value='';el('search').value='';show()};
}
for(const id of ['search','task','study','band'])el(id).oninput=()=>{offset=0;show()};
el('next').onclick=()=>{offset+=50;show()};
el('back').onclick=()=>{offset-=50;show()};
show();
</script></html>"""


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round973.csv').write_text(table(rows))
    (ROOT/'systems_round973.html').write_text(render(rows))
