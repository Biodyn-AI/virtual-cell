"""Portable comparison of the five historical candidates in studies 1011–1015."""
import csv
import gzip
import hashlib
import io
import json
import math

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table
from scripts.systems_round1003 import LEVELS


PINS = {
    'division_boundary_issued.json': 'e62736b7000f635592e87a2b60a3d7ed91c92d05c60b81ddad00725babd37251',
    'division_countdown_issued.json': '0ef94ab055330214d32e7154022aa8fc225392c0d8803d4b580dcd68fd399d90',
    'citrate_innovations_summary.csv.gz': 'a1acabd50fb28d89e6a21e8f73a226c4890570fe54a2a9091310818f19124cc7',
    'growth_gradients_scores.json': 'aa645fc491a29d8315b31f3796dbca57adcb4bea9c85a97809beb214d083e66f',
    'protein_spectrum_scores.json.gz': '449ced47a54f7623f1b6dbb2ebd29e96d7d794321f47b0bedf8d9253a9e36dbd',
    'division_boundary_scores.json': 'cc84a2d55f73e37366566ff991cf82c2a2d0fe78ede6b77d5623e6f5a1e03c8d',
    'division_countdown_scores.json': '5da18ef4e5b96d538e504d7c03d7514eed0e32827b889b34bc18f599dcea2a6b',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode())) if '.csv' in name else json.loads(raw)


def details(row, relative=None, **extra):
    """Align the columns. Limits and omission extrema keep their recorded units."""
    for k in LEVELS:
        for i,side in enumerate(('lower','upper')):
            row[side+k+'_pct'] = relative[k][i] if relative is not None else ''
    row.update(margin=0.,donors='',competitors='',rank='',min_omit='',max_omit='',
               min_omit_pct='',max_omit_pct='',undefined='',nonpositive_omissions='')
    row.update(extra)
    return row


def citrate():
    for s in source('citrate_innovations_summary.csv.gz'):
        key = s['comparison']
        count,draws = int(s['competitors']),int(s['draws'])
        selection = 'fixed' if count==1 else 'reselected'
        kind = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
                'controls':'Controls','innovations1011':'Controls'}.get(key.split('/')[0],selection)
        def bands(suffix):
            return {k:[float(s[side+k+suffix]) for side in ('lower','upper')] for k in LEVELS}
        loss,rival,margin = (float(s[k]) for k in ('loss','rival_loss','margin'))
        # The 2% and 5% contrasts subtract a fraction of each draw's reselected
        # minimum. Preserve both actual point losses and each shifted interval.
        r = comparison(1011,'innovations1011',key,kind,True,'donor '+s['method'],draws==65536,draws,
                       selection,'Citrate',s['site'],'held donor','total variation','donor',
                       loss,rival,rival-loss,100*(rival-loss)/rival,s['winner'],bands(''))
        gain,pct = float(s['gain']),float(s['gain_pct'])
        if not (math.isclose(gain,rival*(1-margin)-loss,abs_tol=1.e-13)
                and math.isclose(pct,100*gain/rival,abs_tol=1.e-9)):
            raise ValueError('Inconsistent citrate margin')
        r.update(gain=gain,gain_percent=pct)
        if margin:
            r['view'] = 'Citrate margins'
        yield details(r,bands('_pct'),margin=margin,donors=int(s['donors']),competitors=count,
                      min_omit=float(s['min_omit']),undefined=int(s['zero_draws']))


def growth():
    scores = source('growth_gradients_scores.json')
    for code,panel in scores['panels'].items():
        site,scope = code.split('_')
        unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
        for key,s in panel['groups'].items():
            selection = 'fixed' if 'fixed_ci' in s else 'reselected'
            kind = {'all':'Full field','previous':'Previous field','controls':'Controls',
                    'matched':'Comparable inputs','new_matched':'Comparable inputs'}.get(key,selection)
            if key.endswith('1012'):
                kind = 'Controls'
            for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                if interval not in s:
                    continue
                r = comparison(scores['study'],'gradients1012',key,kind,scope=='date','crossed '+interval,
                               interval=='ci',panel[draws],selection,'Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],
                               scope,'MAE points',unit,panel['mae'],s['mae'],s['gain'],s['pct'],s['winner'],
                               {k[2:]:v for k,v in s[interval].items()})
                yield details(r,min_omit=s['worst_deletion'],nonpositive_omissions=s['negative'],
                              competitors={'all':103606,'previous':99112,'matched':5460}.get(
                                  key,1 if selection=='fixed' else ''),
                              rank=panel['rank'] if key=='all' else '')


def protein():
    scores = source('protein_spectrum_scores.json.gz')
    def convert(limits):
        return {k.replace('.',''):v for k,v in limits.items()}
    for site,contrasts in scores['sites'].items():
        for key,s in contrasts.items():
            nominee = 'spectrum1013'
            if key.startswith('direct/'):
                nominee = 'spectrum1013/direct_joint'
            elif key.startswith('previous/'):
                nominee = key.removeprefix('previous/')
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field'}.get(key,selection)
            if key.startswith('spectrum1013/'):
                kind = 'Controls'
            for draws,ci in s['absolute'].items():
                r = comparison(scores['study'],nominee,key,kind,True,'participant bootstrap',draws=='65536',
                               int(draws),selection,'Protein',site,'five visible','rank MSE','participant',
                               s['loss'],s['rival'],s['gain'],s['percent'],s['winner'],convert(ci))
                if key.startswith('direct/') and draws=='65536':
                    r['view'] = 'Direct protein'
                yield details(r,convert(s['intervals'][draws]),competitors=s['rivals'],rank=s['rank'] or '',
                              min_omit_pct=min(s['omissions']),max_omit_pct=max(s['omissions']))


def division(name,number,previous):
    scores = source('division_'+name+'_scores.json')
    # Earlier methods can share a prefix. Only the issued variants are controls.
    receipt = 'division_'+name+'_issued.json'
    roster = source(receipt)
    if scores['study']!=number or roster['study']!=number or scores['issued']!=PINS[receipt]:
        raise ValueError('Unexpected division study')
    controls,nominee = roster['names'][:-1],roster['names'][-1]
    for site,scopes in scores['panels'].items():
        for scope,panel in scopes.items():
            for key,s in panel['comparisons'].items():
                group = key in ('full','public','singles','local','original','refits') or (
                    key.startswith('history') and key[7:].isdigit())
                selection = 'reselected' if group else 'fixed'
                kind = {'full':'Full field','public':'Public benchmarks','assignment':'Controls',
                        'refits':'Comparable inputs',previous:'Previous field'}.get(key,selection)
                if key in controls:
                    kind = 'Controls'
                schedule = 'exact recordings' if site.startswith('Clemson') else 'recording bootstrap'
                r = comparison(number,nominee,key,kind,site!='Clemson10' and scope=='all',
                               schedule,True,panel['draws'],selection,'Division',site,scope,'Brier',
                               'recording',panel['nominee'],s['brier'],s['gain'],s['pct'],s['winner'],s['absolute'])
                count = {'full':panel['rivals'],'refits':3,'public':2}.get(key,'' if group else 1)
                yield details(r,s['relative'],min_omit=s['omission'][0],max_omit=s['omission'][1],
                              competitors=count,rank=panel['rank'] if key=='full' else '',
                              undefined=s['undefined'])


def comparisons():
    yield from citrate()
    yield from growth()
    yield from protein()
    yield from division('boundary',1014,'history1010')
    yield from division('countdown',1015,'history1014')

def render(rows):
    # Reuse the earlier table controls and pagination. All data stay in this file.
    style = prior.PAGE.split('<style>')[1].split('</style>')[0]
    page = prior.REPORT.replace('TABLE_STYLE',style).replace('973–981','1011–1015')
    head = page[:page.index('<h1>')]
    controls = page[page.index('<section>'):page.index('<h2>How to read')]
    links = page[page.index('</main><script>'):]
    core = [r for r in rows if r['view']=='Full field']
    public = [r for r in rows if r['view']=='Public benchmarks']
    if (len(core),len(public))!=(15,10):
        raise ValueError('Incomplete primary panels')
    wins = sum(r['gain']>0 for r in core)
    supported = sum(r['lower_gain']>0 for r in public)
    adverse = sum(r['upper_gain']<0 for r in core)
    cards = []
    for task in ('Citrate','Growth','Protein','Division'):
        estimates = [r['gain_percent'] for r in core if r['task']==task]
        benchmarks = [r['gain_percent'] for r in public if r['task']==task]
        if benchmarks:
            note = f'Public set {min(benchmarks):+.2f}% to {max(benchmarks):+.2f}%'
        elif task=='Citrate':
            note = 'One Michigan and two Texas series'
        else:
            note = 'SRI and Pittsburgh'
        cards.append(f'<div><b>{task}</b><strong>{min(estimates):+.2f}% to {max(estimates):+.2f}%</strong>'
                     f'<small>{note}</small></div>')
    head = head.replace('</style>',"""
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(224px,100%),1fr));gap:10px;margin:1.2rem 0}
.cards div{background:#e8eeed;border-radius:10px;padding:1rem}
.cards strong{display:block;font-size:1.3rem;font-variant-numeric:tabular-nums}
td small{font-size:.84em}td:nth-child(3),td:nth-child(8){white-space:normal;overflow-wrap:anywhere;min-width:12em}
td:nth-child(8){max-width:22em}td:nth-child(7){min-width:9rem;white-space:normal;overflow-wrap:anywhere}
button:hover:not(:disabled){border-color:#154c59}
@media(max-width:600px){section{padding:.75rem}.cards{grid-template-columns:1fr 1fr}.cards div{padding:.6rem}
.cards strong{font-size:1rem}button,select,input{font-size:14px}.controls label{max-width:100%}}
</style>""")
    intro = f"""<h1>How close are we to the strongest forecasts?</h1>
<p>Across five studies, the new models had lower error than the strongest tested rival in
<b>{wins} of {len(core)}</b> primary comparisons. Paired intervals favored the rival in
<b>{adverse} of {len(core)}</b>. Against the smaller public benchmark sets for protein and division,
paired intervals favored the new models in <b>{supported} of {len(public)}</b>.</p>
<p>The ranges show the smallest and largest percentage reductions in error against the full field.
Negative values mean higher error. These historical panels overlap and do not count as independent replications.</p>
<div class="cards">{''.join(cards)}</div>
"""
    guide = """<h2>What each comparison measures</h2>
<p><b>Citrate · 1011.</b> Predict six label fractions given their sum. Michigan combines citrate
and isocitrate. Texas and Kidney share a research program. The registered comparison excludes
mixtures containing the candidate. The full field includes them. The
<a href="../docs/systems_citrate_innovations_results.md">limits calculated with answers known</a>
stay outside the rankings.</p>
<p><b>Growth · 1012.</b> Predict growth at the middle dose of a combination. The comparable group
uses the same historical grids. Some full-field rivals have additional plate information.
The alternative sampling schemes and cell line subsets reuse the same sites.</p>
<p><b>Protein · 1013.</b> Predict six simultaneous ranks given five visible counts and 128 paired
examples per participant. The calibrated estimate is the primary candidate. The direct network
comparisons use its output before calibration. The historical stress test includes alternatives
with extra calibration information.</p>
<p><b>Division · 1014 and 1015.</b> Predict an observed split within two hours. Both models use
the same recordings. Clemson 10× is a lower-magnification sensitivity check in the same laboratory
as Clemson 20×. The six main Clemson wells share a plate. Granada well groupings are unknown.</p>
<h2>How to interpret uncertainty</h2>
<p>Reselected groups use their best competitor in each paired draw and omission. Fixed comparisons
keep the named rival. The limits condition on existing forecasts and omit uncertainty from earlier
development. A positive point estimate alone cannot establish superiority across laboratories.
The full criteria also include omission checks and, where specified, multiple schedules.</p>
<p>“Worst omission” gives the smallest gain after removing one unit, in the original error unit
except for protein, which reports percent. Growth reports absolute limits only. If any division
draw has zero rival error, its comparison retains the absolute interval and flags the missing
percentage interval. The CSV keeps these cells blank.</p>
<a href="systems_round1011.csv" download>Download all comparisons</a> ·
<a href="systems_round1008.html">Earlier results, studies 1008–1010</a>
"""
    notes = """const notes={
'Full field':'Compare the five registered candidates with their strongest tested rivals. Some growth alternatives use additional plate information. Citrate and protein include mixtures containing the candidate.',
'Public benchmarks':'The narrower test includes 590 public and conventional combinations for protein and the better of TabDPT and TabICL with limited pilot context for division.',
'Comparable inputs':'The matched growth group covers 5,460 alternatives with historical grids. The new_matched group limits this to new controls and their pairs. Division includes two matched alternatives and their equal mixture.',
'Without own mixtures':'Exclude mixtures containing the candidate. This is the registered citrate comparison for advancement.',
'Previous field':'Compare the candidate with the complete earlier competition before adding the new controls and their mixtures.',
'Controls':'Compare the primary forecasts with their variants and control groups. Assignment tests random ordering within a division image.',
'Direct protein':'Compare the uncalibrated network with four direct controls and the earlier shifted network. These comparisons are descriptive.',
'Citrate margins':'These rows subtract a required 2% or 5% of rival error from the gain in each draw. A positive value clears that margin. Candidate and rival errors remain unadjusted.',
'Sensitivity':'Full fields for alternative growth samples and division recordings. Resolved division cases exclude interrupted tracks.',
'Other schedules':'Alternate participant and donor draws, exact Michigan support and longer draws for fixed growth comparisons. Draw counts exclude empty samples.',
'All comparisons':'All sites, schedules, controls and margins. Check the candidate column for direct and previous-field protein comparisons.'};
"""
    links = links[:links.index('const notes={')]+notes+links[links.index('const el=id=>'):]
    links = links.replace("cell(r.comparison,r.selection)", """cell(r.comparison,
      [r.selection,r.competitors ? r.competitors.toLocaleString('en-US')+(r.competitors===1?' rival':' rivals') : '',
        r.margin ? (100*r.margin)+'% margin' : ''].filter(Boolean).join(' · '))""")
    links = links.replace("cell(fmt(r.gain_percent)+'%')","""const extra = r['lower'+level+'_pct']!==''
      ? fmt(r['lower'+level+'_pct'])+'% to '+fmt(r['upper'+level+'_pct'])+'%'
      : r.undefined ? r.undefined+' draws without a percentage' : '';
    cell(fmt(r.gain_percent)+'%',extra)""")
    links = links.replace("cell(r.error_metric);","""const omission = r.min_omit!=='' ? fmt(r.min_omit) : fmt(r.min_omit_pct)+'%';
    cell(r.error_metric,'Worst omission '+omission);""")
    controls = controls.replace('Gain is rival error minus candidate error.',
                                'Gain is rival error minus candidate error, less any stated citrate margin.')
    keys = list(rows[0])
    payload = json.dumps([keys,[[r[k] for k in keys] for r in rows]],separators=(',',':'),allow_nan=False)
    return head+intro+controls+guide+links.replace('DATA_ROWS',payload.replace('<',r'\u003c'))


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round1011.csv').write_text(table(rows))
    (ROOT/'systems_round1011.html').write_text(render(rows))
