"""Study 1031–1036 historical scores, paired uncertainty and omission checks."""
import json
import math
from pathlib import Path
import runpy

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table
from scripts.systems_round1003 import LEVELS

PINS = {
    'protein_coalitions_issued.json': 'fb106a10bb3251afbf6b85c9f7115af2683295d63ada735c9d95d7d81f3a5fff',
    'protein_coalitions_scores.json.gz': '7b07679cbe194b05d1c6523d054fe7c25d9eb9c0467b7a7e7fcaaee2c4667189',
    'citrate_bridge_issued.json': '2dd2eafade790cba1d761ab8915f925e20b1731ef46811d9062faa623f8f4c94',
    'citrate_bridge_assessment.json': '8bc100634ef9efb02e11414b524dbadd7d60a809e330df5c9cdfaad5510f5037',
    'citrate_bridge_summary.csv.gz': 'cd75adfb5841f2e029f9af6f03f6fc56f21d6fa41b082cfb05692bf7516bef41',
    'growth_conditional_issued.json': '298ddf6a9098c3e8aed9e4b72b91b1c27d7133b83cd82a945fba933023bb5df0',
    'growth_conditional_scores.json': '79ce7809bcf055e8c5d5eee5dda7092425dc23f33972a02ff1e083aaba307c31',
    'division_growthclock_issued.json': 'ad1ab16a0415833dca2a6e4789000e69e06c5f862fecbb7dc1456701aa38feb6',
    'division_growthclock_scores.json': 'a68f5edc368395b83aa2e97182dea6ba2cb271f598049dd215ab8ad5580b3364',
    'division_horizons_issued.json': 'cca5f1ecaf0ecb07a4e3712e906dc53e54c7c6e7a60247c1070cba55889db1a3',
    'division_horizons_scores.json': '27a6bc1133b4a8728970e104543c0398e40caf86997e23d62f32db0e374d2d33',
    'division_direction_issued.json': '838ce2462ad8ab8387e10c528cf4a6897027f08a9650d45873d5194d5a958868',
    'division_direction_scores.json': 'd55b7b895964fb65b61932647c157ee0a76f2830d87b5be1ed56c9e7ccbacc85',
}

# Private reader instance, leaving the frozen 1011 source registry unchanged.
reader = runpy.run_path(str(Path(__file__).with_name('systems_round1011.py')))
reader['PINS'].update(PINS)
source,details = reader['source'],reader['details']


def citrate():
    issued = source('citrate_bridge_issued.json')
    roster = source('citrate_bridge_assessment.json')
    if (issued['study']!=1032 or roster['predictions']!=PINS['citrate_bridge_issued.json']
            or roster['summary_sha256']!=PINS['citrate_bridge_summary.csv.gz']):
        raise ValueError('Mismatched citrate assessment')
    nominee = issued['methods'][-1]
    for s in source('citrate_bridge_summary.csv.gz'):
        key = s['comparison']
        count,draws = int(s['competitors']),int(s['draws'])
        selection = 'fixed' if count==1 else 'reselected'
        kind = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
                'controls':'Controls',nominee:'Controls'}.get(key.split('/')[0],selection)
        def bands(suffix):
            return {k:[float(s[side+k+suffix]) for side in ('lower','upper')] for k in LEVELS}
        loss,rival,margin = (float(s[k]) for k in ('loss','rival_loss','margin'))
        # The 2% and 5% contrasts subtract a fraction of each draw's reselected
        # minimum. Preserve both actual point losses and each shifted interval.
        r = comparison(1032,nominee,key,kind,True,'donor '+s['method'],draws==65536,draws,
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
    scores = source('growth_conditional_scores.json')
    if (scores['study']!=1033 or source('growth_conditional_issued.json')['study']!=scores['study']
            or scores['issued']!=PINS['growth_conditional_issued.json']):
        raise ValueError('Mismatched growth assessment')
    for code,panel in scores['panels'].items():
        site,scope = code.split('_')
        unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
        for key,s in panel['groups'].items():
            selection = 'fixed' if 'fixed_ci' in s else 'reselected'
            kind = {'all':'Full field','previous':'Previous field','controls':'Controls',
                    'matched':'Comparable inputs','new_matched':'Comparable inputs'}.get(key,selection)
            if key.endswith('1033'):
                kind = 'Controls'
            for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                if interval not in s:
                    continue
                r = comparison(scores['study'],'conditional1033',key,kind,scope=='date','crossed '+interval,
                               interval=='ci',panel[draws],selection,'Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],
                               scope,'MAE points',unit,panel['mae'],s['mae'],s['gain'],s['pct'],s['winner'],
                               {k[2:]:v for k,v in s[interval].items()})
                yield details(r,min_omit=s['worst_deletion'],nonpositive_omissions=s['negative'],
                              competitors={'all':117691,'previous':112897,'matched':9045,
                                           'new_matched':10,'controls':45,'singles':484}.get(
                                  key,1 if selection=='fixed' else ''),
                              rank=panel['rank'] if key=='all' else '')


def protein():
    scores = source('protein_coalitions_scores.json.gz')
    issued = source('protein_coalitions_issued.json')
    names = issued['names']
    if issued['study']!=1031 or scores['study']!=1031 or scores['issue']!=PINS['protein_coalitions_issued.json']:
        raise ValueError('Mismatched protein assessment')
    def convert(limits):
        return {k.replace('.',''):v for k,v in limits.items()}
    for site,contrasts in scores['sites'].items():
        for key,s in contrasts.items():
            nominee = names[0]
            if key.startswith('previous/'):
                nominee = key.removeprefix('previous/')
                if nominee not in names:
                    raise ValueError('Unknown protein candidate')
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field'}.get(key,selection)
            if key in names[1:]:
                kind = 'Controls'
            for draws,ci in s['absolute'].items():
                r = comparison(scores['study'],nominee,key,kind,True,'participant bootstrap',draws=='65536',
                               int(draws),selection,'Protein',site,'five visible','rank MSE','participant',
                               s['loss'],s['rival'],s['gain'],s['percent'],s['winner'],convert(ci))
                yield details(r,convert(s['intervals'][draws]),competitors=s['rivals'],rank=s['rank'] or '',
                              min_omit_pct=min(s['omissions']),max_omit_pct=max(s['omissions']))


def division():
    for name,number,previous,count in [('growthclock',1034,1030,132871),
                                      ('horizons',1035,1034,138602),
                                      ('direction',1036,1035,144454)]:
        key = f'history{previous}'
        for row in reader['division'](name,number,key):
            if row['comparison']==key:
                row['competitors'] = count
            yield row


def comparisons():
    yield from protein()
    yield from growth()
    yield from citrate()
    yield from division()


def render(rows):
    # Reuse the earlier table controls and pagination. All data stay in this file.
    style = prior.PAGE.split('<style>')[1].split('</style>')[0]
    page = prior.REPORT.replace('TABLE_STYLE',style).replace('973–981','1031–1036')
    head = page[:page.index('<h1>')]
    controls = page[page.index('<section>'):page.index('<h2>How to read')]
    links = page[page.index('</main><script>'):]
    core = [r for r in rows if r['view']=='Full field']
    public = [r for r in rows if r['view']=='Public benchmarks']
    if (len(core),len(public))!=(17,12):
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
<p>Across six studies, the new models had lower error than the strongest tested rival in
<b>{wins} of {len(core)}</b> primary comparisons. Paired intervals favored the rival in
<b>{adverse} of {len(core)}</b>. Against the smaller public benchmark sets for protein and division,
paired intervals favored the new models in <b>{supported} of {len(public)}</b>.</p>
<p>The ranges show the smallest and largest percentage reductions in error against the full field.
Negative values mean higher error. These historical panels overlap and do not count as independent replications.</p>
<div class="cards">{''.join(cards)}</div>
"""
    guide = """<h2>What each comparison measures</h2>
<p><b>Protein · 1031.</b> Reconstruct six simultaneous protein ranks from five visible counts and
128 paired examples per person. The candidate separates the contributions of visible markers.
These scores are provisional. Independent review reached four of the six cohorts before the pause.
The historical stress test includes alternatives with extra calibration information.</p>
<p><b>Citrate · 1032.</b> Predict six label fractions given their sum. Michigan combines citrate
and isocitrate. Texas lung and kidney share a research program. The registered comparison
excludes mixtures containing the candidate. The full field includes them. See the
<a href="../docs/systems_citrate_bridge_results.md">study report</a> for details.</p>
<p><b>Growth · 1033.</b> Predict middle-dose combination growth from single-agent measurements
and earlier screens. Some full-field rivals have additional plate information.
The alternative sampling schemes and cell line subsets reuse the same sites.</p>
<p><b>Division · 1034–1036.</b> Predict a recorded split within two hours. All three models use
the same recordings. The first fits individual growth trends. The second learns from later
events in the training period. The third compares shape changes with their time reversal. Clemson 10× is a within-laboratory sensitivity, the six main
Clemson wells share one plate and Granada well groupings are unknown.</p>
<a href="systems_changes1036.html">Latest candidate in each panel</a>
<h2>How to interpret uncertainty</h2>
<p>Reselected groups use their best competitor in each paired draw and omission. Fixed comparisons
keep the named rival. The limits condition on existing forecasts and omit uncertainty from earlier
development. A positive point estimate alone cannot establish superiority across laboratories.
The full criteria also include omission checks and, where specified, multiple schedules.</p>
<p>“Worst omission” gives the smallest gain after removing one unit, in the original error unit
except for protein, which reports percent. Growth reports absolute limits only. If any division
draw has zero rival error, its comparison retains the absolute interval and flags the missing
percentage interval. The CSV keeps these cells blank.</p>
<a href="systems_round1031.csv" download>Download all comparisons</a> ·
<a href="systems_round1025.html">Earlier results, studies 1025–1028</a>
"""
    notes = """const notes={
'Full field':'Compare the six registered candidates with their strongest tested rivals. Some growth alternatives use additional plate information. Citrate and protein include mixtures containing the candidate.',
'Public benchmarks':'The narrower test includes 590 public and conventional combinations for protein and the better of TabDPT and TabICL with limited pilot context for division.',
'Comparable inputs':'The matched growth group covers 9,045 alternatives with historical grids. The new_matched group limits this to new controls and their pairs. Division includes two matched alternatives and their equal mixture.',
'Without own mixtures':'Exclude mixtures containing the candidate. This is the registered citrate comparison for advancement.',
'Previous field':'Compare the candidate with the complete earlier competition before adding the new controls and their mixtures.',
'Controls':'Compare the primary forecasts with their variants and control groups. Assignment tests random ordering within a division image.',
'Citrate margins':'These rows subtract a required 2% or 5% of rival error from the gain in each draw. A positive value clears that margin. Candidate and rival errors remain unadjusted.',
'Sensitivity':'Full fields for alternative growth samples and division recordings. Resolved division cases exclude interrupted tracks.',
'Other schedules':'Alternate participant and donor draws, exact Michigan support and longer draws for fixed growth comparisons. Draw counts exclude empty samples.',
'All comparisons':'All sites, schedules, controls and margins. Check the candidate column for previous-field protein comparisons.'};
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
    (ROOT/'systems_round1031.csv').write_text(table(rows))
    (ROOT/'systems_round1031.html').write_text(render(rows))
