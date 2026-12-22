"""Study 1025–1028 historical scores, paired uncertainty and omission checks."""
import math
from pathlib import Path
import runpy

from scripts.systems_round1018 import render as previous_layout
from scripts.systems_round973 import ROOT, comparison, table
from scripts.systems_round1003 import LEVELS

PINS = {
    'citrate_dispersion_issued.json': 'bafee829969fe154319b0886edd39b552fb183010eb40c784c3e820a713fa390',
    'citrate_dispersion_assessment.json': '831e5a075ce8856f220075f21a69d604625a02f5f0e2fb86464c1362c342a25f',
    'citrate_dispersion_summary.csv.gz': 'e9b305591950821d288b7fa1cfbc18527fc1c621eed5c73413581d33ef53761b',
    'growth_bridge_issued.json': '918d71a15832a68a8bd60505217f0c7eece65073045aa405f16ac2fa015971d2',
    'growth_bridge_scores.json': 'e6054cb60344939b1440d14d5063b815f093d0870f131bcf47d584f11534ae99',
    'protein_recalibration_issued.json': '8c0a24818d2bc299db7ff957124b1f2eaee22cb235feb8a0fba850ae360ffbe5',
    'protein_recalibration_scores.json.gz': '585bf61dabcba5ad28cc29e5e8c6de083a9c2f19bb87506b1b51a8ac2bb281e5',
    'division_paths_issued.json': 'c9ac91454a1a4a36e58dfd1fe9e4badfb726fb6968e164c9da1b3f98974798d6',
    'division_paths_scores.json': '897948f1faa470619df397db72c4cdc849895149f37e56f709fc2fa171ea96f4',
}

# Private reader instance, leaving the frozen 1011 source registry unchanged.
reader = runpy.run_path(str(Path(__file__).with_name('systems_round1011.py')))
reader['PINS'].update(PINS)
source,details = reader['source'],reader['details']


def citrate():
    issued = source('citrate_dispersion_issued.json')
    roster = source('citrate_dispersion_assessment.json')
    if (issued['study']!=1027 or roster['predictions']!=PINS['citrate_dispersion_issued.json']
            or roster['summary_sha256']!=PINS['citrate_dispersion_summary.csv.gz']):
        raise ValueError('Mismatched citrate assessment')
    nominee = issued['methods'][-1]
    for s in source('citrate_dispersion_summary.csv.gz'):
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
        r = comparison(1027,nominee,key,kind,True,'donor '+s['method'],draws==65536,draws,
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
    scores = source('growth_bridge_scores.json')
    if (scores['study']!=1026 or source('growth_bridge_issued.json')['study']!=scores['study']
            or scores['issued']!=PINS['growth_bridge_issued.json']):
        raise ValueError('Mismatched growth assessment')
    for code,panel in scores['panels'].items():
        site,scope = code.split('_')
        unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
        for key,s in panel['groups'].items():
            selection = 'fixed' if 'fixed_ci' in s else 'reselected'
            kind = {'all':'Full field','previous':'Previous field','controls':'Controls',
                    'matched':'Comparable inputs','new_matched':'Comparable inputs'}.get(key,selection)
            if key.endswith('1026'):
                kind = 'Controls'
            for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                if interval not in s:
                    continue
                r = comparison(scores['study'],'bridge1026',key,kind,scope=='date','crossed '+interval,
                               interval=='ci',panel[draws],selection,'Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],
                               scope,'MAE points',unit,panel['mae'],s['mae'],s['gain'],s['pct'],s['winner'],
                               {k[2:]:v for k,v in s[interval].items()})
                yield details(r,min_omit=s['worst_deletion'],nonpositive_omissions=s['negative'],
                              competitors={'all':112896,'previous':108202,'matched':7750,
                                           'new_matched':10,'controls':45,'singles':474}.get(
                                  key,1 if selection=='fixed' else ''),
                              rank=panel['rank'] if key=='all' else '')


def protein():
    scores = source('protein_recalibration_scores.json.gz')
    issued = source('protein_recalibration_issued.json')
    names = issued['names']
    if issued['study']!=1025 or scores['study']!=1025 or scores['issue']!=PINS['protein_recalibration_issued.json']:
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
    for row in reader['division']('paths',1028,'history1021'):
        if row['comparison']=='history1021':
            row['competitors'] = 121772
        yield row


def comparisons():
    yield from protein()
    yield from growth()
    yield from citrate()
    yield from division()


def render(rows):
    """Reuse the offline controls and the dynamic counts. Keep row payload untouched."""
    page = previous_layout(rows)
    start = page.index('<h2>What each comparison measures')
    stop = page.index('<h2>How to interpret uncertainty',start)
    guide = """<h2>What each comparison measures</h2>
<p><b>Protein · 1025.</b> Predict six simultaneous protein ranks from five visible counts and
128 paired examples per person. The model checks predicted quantiles against held reference
cells. The historical stress test includes alternatives with extra calibration information.</p>
<p><b>Growth · 1026.</b> Predict middle-dose combination growth using archived measurements
on other plates. Some full-field rivals have additional plate information. The alternative
resampling schemes and cell line subsets reuse the same sites.</p>
<p><b>Citrate · 1027.</b> Predict six label fractions given their sum. Michigan combines
citrate and isocitrate. Texas lung and kidney share a research program. The registered comparison
excludes mixtures containing the candidate. The full field includes them. See the
<a href="../docs/systems_citrate_dispersion_results.md">study report</a> for distributional checks.</p>
<p><b>Division · 1028.</b> Predict a recorded split within two hours from the order of earlier
shape and movement changes. Clemson 10× is a sensitivity in the same laboratory as Clemson 20×.
The six main Clemson wells share a plate. Granada well groupings are unknown.</p>
"""
    head = page[:start].replace('1018–1021','1025–1028')
    body = page[stop:].replace('systems_round1018.csv','systems_round1025.csv')
    body = body.replace('systems_changes1021.html','systems_changes1028.html')
    body = body.replace('systems_round1011.html','systems_round1018.html').replace('1011–1015','1018–1021')
    # No separate uncalibrated network was tested in this round.
    old = body.index("'Direct protein':")
    body = body[:old]+body[body.index("'Citrate margins':",old):]
    body = body.replace('6,555 alternatives','7,750 alternatives').replace(
        'direct and previous-field protein comparisons','previous-field protein comparisons')
    return head+guide+body


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round1025.csv').write_text(table(rows))
    (ROOT/'systems_round1025.html').write_text(render(rows))
