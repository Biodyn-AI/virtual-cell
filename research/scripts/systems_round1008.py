"""Offline supplement for three historical comparisons that followed studies 1003–1007."""
import csv
import gzip
import hashlib
import io
import json

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table
from scripts.systems_round1003 import ISOTOPE_DETAILS, LEVELS


PINS = {
    'growth_absence_scores.json': '10c86726f47f85b6bb57bbc685bc8647956f5efaecdcaf470b81e1d9c784af32',
    'citrate_thresholds_summary.csv.gz': 'ec9e9f70f5d7a02381710b3ae307e2d747ee9e6bcc4f7cfbe67a34dfe585f245',
    'division_transfer_scores.json': '6bf4e2f4011aaea09a9c321643f9c63fa23332ec07a736d9a270adc61375c6dc',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode())) if '.csv' in name else json.loads(raw)


def growth():
    name = 'absence'
    scores = source('growth_'+name+'_scores.json')
    study = scores['study']
    for code,panel in scores['panels'].items():
        site,scope = code.split('_')
        unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
        for key,s in panel['groups'].items():
            selection = 'fixed' if 'fixed_ci' in s else 'reselected'
            kind = {'all':'Full field','previous':'Previous field','controls':'Controls',
                    'matched':'Comparable inputs','new_matched':'Comparable inputs'}.get(key)
            if not kind and key.endswith('_matched'):
                kind = 'Earlier comparable inputs'
            if key.endswith(str(study)):
                kind = 'Controls'
            for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                if interval in s:
                    yield comparison(study,name+str(study),key,kind or selection,scope=='date',
                                     'crossed '+interval,interval=='ci',panel[draws],selection,'Growth',
                                     {'FF':'SRI','FG':'Pittsburgh'}[site],scope,'MAE points',unit,
                                     panel['mae'],s['mae'],s['gain'],s['pct'],s['winner'],
                                     {k[2:]:v for k,v in s[interval].items()})


def citrate(row):
    key = row['comparison']
    select = 'fixed' if int(row['competitors'])==1 else 'reselected'
    groups = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
              'controls':'Controls','thresholds1009':'Controls'}
    kind = groups.get(key.split('/')[0],select)
    draws = int(row['draws'])
    rec = comparison(1009,'thresholds1009',key,kind,True,'donor '+row['method'],draws==65536,draws,
                     select,'Citrate',row['site'],'held donor','total variation','donor',
                     *[float(row[k]) for k in ('loss','rival_loss','gain','gain_pct')],row['winner'],
                     {k:[float(row['lower'+k]),float(row['upper'+k])] for k in LEVELS})
    for field in ISOTOPE_DETAILS:
        rec[field] = (int if field in ('donors','competitors') else float)(row[field])
    return rec


def division(name,previous):
    scores = source('division_'+name+'_scores.json')
    for site,scopes in scores['panels'].items():
        for scope,panel in scopes.items():
            for key,s in panel['comparisons'].items():
                group = key in ('full','public','singles','local','original','refits') or (
                    key.startswith('history') and key[7:].isdigit())
                selection = 'reselected' if group else 'fixed'
                kind = {'full':'Full field','public':'Public benchmarks','assignment':'Controls',
                        'refits':'Comparable inputs',previous:'Previous field'}.get(key,selection)
                if key.startswith(name+'_'):
                    kind = 'Controls'
                schedule = 'exact recordings' if site.startswith('Clemson') else 'recording bootstrap'
                yield comparison(scores['study'],name+'_joint',key,kind,site!='Clemson10' and scope=='all',
                                 schedule,True,panel['draws'],selection,'Division',site,scope,'Brier',
                                 'recording',panel['nominee'],s['brier'],s['gain'],s['pct'],s['winner'],s['absolute'])


def panels():
    yield from growth()
    for row in source('citrate_thresholds_summary.csv.gz'):
        if float(row['margin'])==0:
            yield citrate(row)
    yield from division('transfer','history1007')


def comparisons():
    # Keep one ordered schema for lossless CSV and embedded JSON.
    for row in panels():
        for key in ISOTOPE_DETAILS:
            row.setdefault(key,'')
        yield row


def render(rows):
    # Reuse the complete offline table and controls, with text confined to this supplement.
    style = prior.PAGE.split('<style>')[1].split('</style>')[0]
    page = prior.REPORT.replace('TABLE_STYLE',style).replace('973–981','1008–1010')
    page = page.replace('<option>Protein</option>', '')
    page = page.replace('systems_round973.csv','systems_round1008.csv')
    page = page.replace('systems_round973_results.md','systems_round1003_results.md')
    headline = page[:page.index('<h1>')]
    controls = page[page.index('<section>'):page.index('<h2>How to read')]
    links = page[page.index('<a href="systems_round1008.csv"'):]
    core = [r for r in rows if r['view']=='Full field']
    public = [r['gain_percent'] for r in rows if r['view']=='Public benchmarks']
    clemson = {r['comparison']:r for r in rows if r['panel']=='Clemson20' and r['scope']=='all'}
    growth_gain = [r['gain_percent'] for r in rows if r['comparison']=='signal1003'
                   and r['schedule_role']=='main' and r['panel_role']=='primary']
    growth_gap = [-r['gain_percent'] for r in rows if r['comparison']=='matched'
                  and r['view']=='Comparable inputs' and r['task']=='Growth']
    fixed = [r for r in rows if r['comparison']=='disagreement1004' and r['schedule_role']=='main']
    changes = [r['gain_percent'] for r in fixed]
    deficits = [-r['gain_percent'] for r in core if r['task']=='Citrate']
    if [r['panel'] for r in fixed if r['lower_gain']>0]!=['Michigan']:
        raise ValueError('Citrate intervals changed')
    leads = sum(r['gain']>0 for r in core)
    losses = sum(r['upper_gain']<0 for r in core)
    page = headline+f"""<h1>Do the follow-up models beat the strongest rivals?</h1>
<p>On the original error measures the three new forecasts led in <b>{leads} of {len(core)}</b>
primary panels. The designated intervals favored rivals in <b>{losses} of {len(core)}</b>.
These are further historical comparisons on previously studied observations.</p>
<p><b>Growth.</b> The change reduced error by {min(growth_gain):.2f}–{max(growth_gain):.2f}%
against the previous nominee. Both paired intervals included zero. Error remained
{min(growth_gap):.2f}–{max(growth_gap):.2f}% above the best alternatives using comparable inputs.</p>
<p><b>Citrate.</b> Across the three panels, error fell {min(changes):.2f}–{max(changes):.2f}%
against the previous nominee. Only the Michigan interval excluded zero at 65,536 draws.
Error remained {min(deficits):.2f}–{max(deficits):.2f}% above the strongest alternatives.</p>
<p><b>Division.</b> Error fell {min(public):.2f}–{max(public):.2f}% against the public benchmarks.
At Clemson 20×, the gain of {clemson['history1007']['gain_percent']:+.5f}% against the previous
field became {clemson['full']['gain_percent']:+.5f}% against all competitors. These tiny
differences illustrate why the choice of benchmark matters.</p>
<p><a href="systems_round1003.html">Earlier comparisons, studies 1003–1007</a></p>
"""+controls+"""<h2>How to read these tests</h2>
<p>Growth predicts middle-dose combinations. Subsets reuse sites and cell lines.
Citrate predicts label distributions given the total amount labeled. Michigan combines
citrate and isocitrate. Texas and Kidney share a research program. Division predicts
a recorded split within two hours. Both Clemson panels come from the same laboratory.
Counting panels overstates the number of independent tests.</p>
<p>Group comparisons reselect the leader in each draw. Fixed comparisons retain their named rival.
Limits condition on existing forecasts and omit uncertainty from earlier model development.
Only zero-margin citrate differences appear here. The <a href="systems_citrate_thresholds_summary.csv.gz">donor
comparisons</a> include the 2% and 5% margins.</p>
"""+links
    notes = """const notes={
'Full field':'Compare each nominee with every eligible rival at the primary sites. This includes mixtures containing the candidate in citrate. Some growth alternatives use extra plate information.',
'Public benchmarks':'Division faces the better of TabDPT and TabICL with limited pilot context. Earlier specialists also beat these benchmarks.',
'Comparable inputs':'Matched growth methods use the full historical grids. The new_matched group limits this to new controls and their pairs. Division includes two matched alternatives and their equal mixture.',
'Without own mixtures':'Exclude every mixture containing the candidate. This is the registered citrate comparison for advancement.',
'Previous field':'Compare each nominee against the previous competition, reselecting the winner at every draw.',
'Controls':'Compare the proposed methods with their own variants or controls at the primary sites.',
'Sensitivity':'Alternative growth subsets and lower-magnification recordings. Resolved division rows exclude interrupted tracks.',
'Other schedules':'Alternate donor draws, exact Michigan support and longer draws for fixed growth comparisons. Draw counts exclude empty samples.',
'All comparisons':'Includes earlier fields, individual rivals, controls and all schedules.'};
"""
    page = page[:page.index('const notes={')]+notes+page[page.index('const el=id=>'):]
    page = page.replace("cell(fmt(r.gain_percent)+'%')",
                        """const extra = r.min_omit==='' ? '' :
      fmt(r['lower'+level+'_pct'])+'% to '+fmt(r['upper'+level+'_pct'])+
      '% · min omission '+fmt(r.min_omit);
    cell(fmt(r.gain_percent)+'%',extra)""")
    keys = list(rows[0])
    payload = json.dumps([keys,[[r[k] for k in keys] for r in rows]],separators=(',',':'),allow_nan=False)
    return page.replace('DATA_ROWS',payload.replace('<',r'\u003c'))


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round1008.csv').write_text(table(rows))
    (ROOT/'systems_round1008.html').write_text(render(rows))
