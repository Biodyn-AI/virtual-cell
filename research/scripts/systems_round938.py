"""Cross-study audit of nominated models, full fields and public reference groups."""
import csv
import gzip
import io
import json

from scripts.systems_round930 import ROOT,row


def report():
    rows = []
    def add(pool,*entries):
        rows.append(dict(study=study,nominee=nominee,pool=pool,**row(*entries)))

    for study,key in [(942,'precision_score'),(943,'scale'),(947,'reconcile')]:
        with gzip.open(ROOT/f'systems_cd4_{key}_comparisons.json.gz') as f:
            scores = json.load(f)
        for site,entries in scores['sites'].items():
            for group,pool in [('full','all'),('conventional_public','public and conventional')]:
                q = entries[group]
                nominee = q['model']
                add(pool,'CD4',site,'full','rank MSE','participant',1.-.05/6,q['loss'],q['rival'],
                    q['gain'],q['percent'],q['limits']['65536']['family'],q['winner'])

    for study,key,nominee in [(938,'recalibration','recal_distribution'),(944,'pilot','pilot_support')]:
        scores = json.loads((ROOT/f'systems_division_{key}_scores.json').read_text())
        for site,settings in scores['panels'].items():
            for scope,panel in settings.items():
                for group,pool in [('full','all'),('public','public')]:
                    q = panel['comparisons'][group]
                    add(pool,'Division',site,scope,'Brier','recording',.99375,panel['nominee'],
                        q['brier'],q['gain'],q['pct'],q['absolute']['99375'],q['winner'])

    for study,key in [(940,'transfer'),(946,'interactions')]:
        nominee = key+str(study)
        scores = json.loads((ROOT/f'systems_growth_{key}_scores.json').read_text())
        for name,panel in scores['panels'].items():
            site,scope = name.split('_')
            q = panel['groups']['all']
            clock = 'experiment' if scope=='experiment' else 'date'
            add('all','Growth',{'FF':'SRI','FG':'Pittsburgh'}[site],scope,'MAE in growth points',
                'pair, line, '+clock,.975,panel['mae'],q['mae'],q['gain'],q['pct'],q['ci']['0.975'],q['winner'])

    for study,key in [(939,'transport'),(945,'anchor')]:
        nominee = key+str(study)
        with gzip.open(ROOT/f'systems_citrate_{key}_summary.csv.gz','rt') as f:
            for q in csv.DictReader(f):
                if (q['draws']=='65536' and q['endpoint']=='TV' and float(q['margin'])==0.
                        and q['comparison'] in ('field','expanded')):
                    site = {'Michigan':'Michigan brain','Texas':'Texas lung','Kidney':'Texas kidney'}[q['site']]
                    pool = 'all' if q['comparison']=='expanded' else 'without nominee mixtures'
                    add(pool,'Citrate',site,q['comparison'],'total variation','donor',.975,
                        float(q['loss']),float(q['rival_loss']),float(q['gain']),float(q['gain_pct']),
                        [float(q['lower975']),float(q['upper975'])],q['winner'])
    return sorted(rows,key=lambda r:(r['study'],r['panel'],r['scope'],r['pool']))


def render():
    rows = report()
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__=='__main__':
    target = ROOT/'systems_round938.csv'
    content = render()
    if target.exists():
        if target.read_text()!=content:
            raise ValueError('Saved report differs from the underlying comparisons')
    else:
        with target.open('x') as out:
            out.write(content)
    print(target)
