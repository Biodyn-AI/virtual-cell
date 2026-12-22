"""Portable paired error comparisons across the historical tests in studies 991–996."""
import csv
import gzip
import hashlib
import io
import json

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table


PINS = {
    'protein_orderflow_scores.json.gz': 'e4daf2c2b111fc6312b1e333d2a079b4c4286fb6da511a6bf35b4e6345901263',
    'growth_calibration_scores.json': '934425c6df6b4349d5c4355ec424d6448921c975be059519ee46c507be577b25',
    'citrate_convolution_summary.csv.gz': '8f812c38c65c69516aa552d2ff9f963e592705bf73002d4a0fe1e482719e4283',
    'division_population_scores.json': '6712f2c54a228f85d69b8615f2ac2a43026af022a374bb50b980ba4efc540414',
    'division_environment_scores.json': 'f52f5f4a8555f03ff60dd857c70d3ccaa1e6dc3ffa74d99c78ea866292fed495',
    'division_residuals_scores.json': '5c09c1ed8ccad2b5ec748bf3f9255ed044cc3e38180f90dcb9888a37e4160d44',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode())) if '.csv' in name else json.loads(raw)


def protein():
    scores = source('protein_orderflow_scores.json.gz')
    for site,contrasts in scores['sites'].items():
        for key,s in contrasts.items():
            nominee = key.removeprefix('previous/') if key.startswith('previous/') else 'orderflow991'
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field',
                    'orderflow991':'Controls'}.get(key.split('/')[0],selection)
            for draws,ci in s['absolute'].items():
                yield comparison(991,nominee,key,kind,True,'participant bootstrap',
                                 draws=='65536',int(draws),selection,'Protein',site,'five visible',
                                 'rank MSE','participant',s['loss'],s['rival'],s['gain'],s['percent'],
                                 s['winner'],{k.replace('.',''):v for k,v in ci.items()})


def growth():
    name = 'calibration'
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


def citrate():
    for s in source('citrate_convolution_summary.csv.gz'):
        if float(s['margin']):  # Keep the error contrast without a margin adjustment.
            continue
        key = s['comparison']
        selection = 'fixed' if int(s['competitors'])==1 else 'reselected'
        kind = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
                'controls':'Controls','convolution993':'Controls'}.get(key.split('/')[0],selection)
        yield comparison(993,'convolution993',key,kind,True,'donor '+s['method'],
                         s['draws']=='65536',int(s['draws']),selection,'Citrate',s['site'],
                         'held donor','total variation','donor',
                         *[float(s[k]) for k in ('loss','rival_loss','gain','gain_pct')],s['winner'],
                         {k:[float(s['lower'+k]),float(s['upper'+k])] for k in ('95','975','99375')})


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


def comparisons():
    yield from protein()
    yield from growth()
    yield from citrate()
    yield from division('population','history987')
    yield from division('environment','history994')
    yield from division('residuals','history995')


def render(rows):
    # Reuse the validated interactive table. Replace the previous study commentary
    # around the embedded JSON so no method identifiers or source values change.
    head, payload = prior.render(rows).split('const [keys,values]=')
    # Keep the numeric first paragraph and supply the interpretation for this report.
    intro = head.split('</p>')[0].replace('973–981','991–996')+'</p>\n'
    table_section = head[head.index('<section>'):]
    intro += """<p>The three division studies use the same recordings. These comparisons score the predicted
probabilities. The analysis covers the separate count of detected divisions at a fixed alert budget.</p>
"""
    table_section = table_section.replace('The three division methods share recordings. ', '')
    table_section = table_section.replace('Both growth studies reuse sites and cell lines.',
                                          'Growth subsets reuse the same sites and cell lines.')
    table_section = table_section.replace('systems_round973','systems_round991')
    values,script = payload.split(';\nconst reports=')
    script = script.replace('including growth design 974L, which reuses the same sites.',
                            'including the growth subsets and lower-magnification recordings.')
    script = script.replace('Growth only. The matched group','For growth, the matched group')
    script = script.replace('These groups target comparable information access across methods.',
                            'Division compares the two matched refits and their equal mixture.')
    return intro+table_section+'const [keys,values]='+values+';\nconst reports='+script


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round991.csv').write_text(table(rows))
    (ROOT/'systems_round991.html').write_text(render(rows))
