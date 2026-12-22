"""Cross-task table of historical errors. Confidence limits are always in native units."""
import csv
import gzip
import io
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]/'results'


def row(task,panel,scope,error,unit,level,nominee,best,gain,pct,limits,winner):
    if not (math.isfinite(nominee) and 0<=nominee and best>0 and
            math.isclose(best-nominee,gain,abs_tol=1.e-13) and
            math.isclose(pct,100*gain/best,abs_tol=1.e-9) and
            math.isfinite(limits[0]) and math.isfinite(limits[1]) and limits[0]<=limits[1]):
        raise ValueError(f'Check gain and confidence interval for {task} {panel} {scope}')
    return dict(task=task,panel=panel,scope=scope,error_metric=error,
                nominee_error=nominee,best_rival_error=best,gain=gain,gain_percent=pct,
                resampling_unit=unit,confidence=level,lower_gain=limits[0],upper_gain=limits[1],winner=winner)


def report():
    rows = []
    with gzip.open(ROOT/'systems_cd4_marginal_score_comparisons.json.gz') as f:
        scores = json.load(f)
    for site,entries in scores['sites'].items():
        q = entries['full']
        rows.append(row('CD4',site,'full','rank MSE','participant',1.-.05/6,q['loss'],q['rival'],
                        q['gain'],q['percent'],q['limits']['65536']['family'],q['winner']))
    division = json.loads((ROOT/'systems_division_context_scores.json').read_text())
    for site,settings in division['panels'].items():
        for scope,panel in settings.items():
            q = panel['comparisons']['full']
            rows.append(row('Division',site,scope,'Brier','recording',.99375,panel['nominee'],q['brier'],
                            q['gain'],q['pct'],q['absolute']['99375'],q['winner']))
    growth = json.loads((ROOT/'systems_growth_contextual_scores.json').read_text())
    for name,panel in growth['panels'].items():
        site,scope = name.split('_')
        q = panel['groups']['all']
        clock = 'experiment' if scope=='experiment' else 'date'
        rows.append(row('Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],scope,'MAE in growth points',
                        'pair, line, '+clock,.975,panel['mae'],q['mae'],q['gain'],q['pct'],
                        q['ci']['0.975'],q['winner']))
    with gzip.open(ROOT/'systems_citrate_context_summary.csv.gz','rt') as f:
        for q in csv.DictReader(f):
            if (q['draws']=='65536' and q['endpoint']=='TV' and float(q['margin'])==0.
                    and q['comparison'] in ('field','expanded')):
                site = {'Michigan':'Michigan brain','Texas':'Texas lung','Kidney':'Texas kidney'}[q['site']]
                rows.append(row('Citrate',site,q['comparison'],'total variation','donor',.975,
                                float(q['loss']),float(q['rival_loss']),float(q['gain']),float(q['gain_pct']),
                                [float(q['lower975']),float(q['upper975'])],q['winner']))
    return rows


def render():
    rows = report()
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__=='__main__':
    target = ROOT/'systems_round930.csv'
    content = render()
    if target.exists():
        if target.read_text()!=content:
            raise ValueError('Saved report differs from the underlying comparisons')
    else:
        with target.open('x') as out:
            out.write(content)
    print(target)
