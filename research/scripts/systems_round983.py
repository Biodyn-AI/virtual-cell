"""Portable paired error comparisons across the historical tests in studies 983–988."""
import csv
import gzip
import hashlib
import io
import json

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table


PINS = {
    'protein_costain_scores.json.gz': '936f52eebee83ba7a97aae7cc0f738d4f545af82b27b36fbbcc571c74f29ea97',
    'growth_neighbors_scores.json': '648b6869961bc4158a0585ab5152df944efc1ab0acf36e66bb43b6b52eba530f',
    'citrate_percentile_summary.csv.gz': '8f1e146b84215954e1b04d225cc1a02969fa5164ca2df944c20fcb4a45330368',
    'division_duel_scores.json': '6fc16289ab1adac1f1858d4da6c8bb9c88c9ffa21d5d649a0ad802b1a750ff4a',
    'growth_thinning_scores.json': 'ea6e2b3c5ee602623502403d2e18b451a71ca1ac6e9c059b770d6dcab5a3be30',
    'division_prevalence_scores.json': '98b73ed4ad3c1db691150878976a1405d7e99301eeb204ec97edf33808726d2d',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode())) if '.csv' in name else json.loads(raw)


def protein():
    scores = source('protein_costain_scores.json.gz')
    for site,contrasts in scores['sites'].items():
        for key,s in contrasts.items():
            nominee = key.removeprefix('previous/') if key.startswith('previous/') else 'costain983'
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field',
                    'costain983':'Controls'}.get(key.split('/')[0],selection)
            for draws,ci in s['absolute'].items():
                yield comparison(983,nominee,key,kind,True,'participant bootstrap',
                                 draws=='65536',int(draws),selection,'Protein',site,'five visible',
                                 'rank MSE','participant',s['loss'],s['rival'],s['gain'],s['percent'],
                                 s['winner'],{k.replace('.',''):v for k,v in ci.items()})


def growth(name):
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
    for s in source('citrate_percentile_summary.csv.gz'):
        if float(s['margin']):  # Keep the error contrast without a margin adjustment.
            continue
        key = s['comparison']
        selection = 'fixed' if int(s['competitors'])==1 else 'reselected'
        kind = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
                'controls':'Controls','percentile985':'Controls'}.get(key.split('/')[0],selection)
        yield comparison(985,'percentile985',key,kind,True,'donor '+s['method'],
                         s['draws']=='65536',int(s['draws']),selection,'Citrate',s['site'],
                         'held donor','total variation','donor',
                         *[float(s[k]) for k in ('loss','rival_loss','gain','gain_pct')],s['winner'],
                         {k:[float(s['lower'+k]),float(s['upper'+k])] for k in ('95','975','99375')})


def division(name,previous):
    scores = source('division_'+name+'_scores.json')
    for site,scopes in scores['panels'].items():
        for scope,panel in scopes.items():
            for key,s in panel['comparisons'].items():
                group = key in ('full','public','singles','local','original') or (
                    key.startswith('history') and key[7:].isdigit())
                selection = 'reselected' if group else 'fixed'
                kind = {'full':'Full field','public':'Public benchmarks','assignment':'Controls',
                        previous:'Previous field'}.get(key,selection)
                if key.startswith(name+'_'):
                    kind = 'Controls'
                schedule = 'exact recordings' if site.startswith('Clemson') else 'recording bootstrap'
                yield comparison(scores['study'],name+'_joint',key,kind,site!='Clemson10' and scope=='all',
                                 schedule,True,panel['draws'],selection,'Division',site,scope,'Brier',
                                 'recording',panel['nominee'],s['brier'],s['gain'],s['pct'],s['winner'],s['absolute'])


def comparisons():
    yield from protein()
    yield from growth('neighbors')
    yield from citrate()
    yield from division('duel','history981')
    yield from division('prevalence','history986')
    yield from growth('thinning')


def render(rows):
    # Reuse the validated interactive table. Replace the previous study commentary
    # around the embedded JSON so no method identifiers or source values change.
    head, payload = prior.render(rows).split('const [keys,values]=')
    # Keep the numeric first paragraph and supply the interpretation for this report.
    intro = head.split('</p>')[0].replace('973–981','983–988')+'</p>\n'
    table_section = head[head.index('<section>'):]
    intro += """<p>The division comparisons here assess predicted probabilities. The accompanying analysis
covers the separate 986 count of detected divisions at a fixed alert budget. In Granada the
986 and 987 nominees have the same recorded Brier score.</p>
"""
    table_section = table_section.replace('The three division methods','Both division methods')
    table_section = table_section.replace('systems_round973','systems_round983')
    values,script = payload.split(';\nconst reports=')
    script = script.replace('including growth design 974L, which reuses the same sites.',
                            'including the growth subsets and lower-magnification recordings.')
    return intro+table_section+'const [keys,values]='+values+';\nconst reports='+script


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round983.csv').write_text(table(rows))
    (ROOT/'systems_round983.html').write_text(render(rows))
