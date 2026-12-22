"""Round 954–957. Contrast the same nominee with broad and restricted rival sets."""
import csv
import gzip
import io
import json

from scripts.systems_round930 import ROOT,row


def report():
    rows = []
    def add(pool,*entries):
        rows.append(dict(study=study,nominee=nominee,pool=pool,**row(*entries)))

    study,nominee = 954,'surprise_state'
    scores = json.loads((ROOT/'systems_division_surprise_scores.json').read_text())
    for site,settings in scores['panels'].items():
        for scope,panel in settings.items():
            for group,pool in [('full','all'),('public','public'),('history949','previous field'),
                               ('jump_state','previous nominee')]:
                q = panel['comparisons'][group]
                add(pool,'Division',site,scope,'Brier','recording',.99375,panel['nominee'],
                    q['brier'],q['gain'],q['pct'],q['absolute']['99375'],q['winner'])

    study,nominee = 955,'generator955'
    groups = {'expanded':'all','previous':'previous field','channels950':'previous nominee',
              'field':'without nominee mixtures'}
    with gzip.open(ROOT/'systems_citrate_generator_summary.csv.gz','rt') as f:
        for q in csv.DictReader(f):
            if (q['draws']=='65536' and q['endpoint']=='TV' and float(q['margin'])==0.
                    and q['comparison'] in groups):
                site = {'Michigan':'Michigan brain','Texas':'Texas lung','Kidney':'Texas kidney'}[q['site']]
                add(groups[q['comparison']],'Citrate',site,'full','total variation','donor',.975,
                    float(q['loss']),float(q['rival_loss']),float(q['gain']),float(q['gain_pct']),
                    [float(q['lower975']),float(q['upper975'])],q['winner'])

    study,nominee = 956,'covariance956'
    scores = json.loads((ROOT/'systems_growth_covariance_scores.json').read_text())
    for name,panel in scores['panels'].items():
        site,scope = name.split('_')
        clock = 'experiment' if scope=='experiment' else 'date'
        for group,pool in [('all','all'),('previous','previous field'),('matched','matched'),
                           ('singles','individuals'),('nci','NCI'),('geometry951','previous nominee')]:
            q = panel['groups'][group]
            add(pool,'Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],scope,'MAE in growth points',
                'pair, line, '+clock,.975,panel['mae'],q['mae'],q['gain'],q['pct'],q['ci']['0.975'],q['winner'])

    study,nominee = 957,'balance957'
    with gzip.open(ROOT/'systems_cd4_balance_comparisons.json.gz') as f:
        scores = json.load(f)
    for site,entries in scores['sites'].items():
        for group,pool in [('full','all'),('conventional_public','public and conventional'),
                           ('previous','previous field'),('populations953','previous nominee')]:
            q = entries[group]
            if q['model']!=nominee:
                raise ValueError('Changed CD4 nominee')
            add(pool,'CD4',site,'full','rank MSE','participant',1.-.05/6,q['loss'],q['rival'],
                q['gain'],q['percent'],q['limits']['65536']['family'],q['winner'])
    return sorted(rows,key=lambda r:(r['study'],r['panel'],r['scope'],r['pool']))


def render():
    rows = report()
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__=='__main__':
    target = ROOT/'systems_round954.csv'
    content = render()
    if target.exists():
        if target.read_text()!=content:
            raise ValueError('Saved report differs from the underlying comparisons')
    else:
        with target.open('x') as out:
            out.write(content)
    print(target)
