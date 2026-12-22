"""Audit the published prostate figure's gene-wise AUROC by explicit donor pairs."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np


def gene_pairs(labels,scores):
    positive=[s for y,s in zip(labels,scores) if y==1]
    negative=[s for y,s in zip(labels,scores) if y==0]
    pairs=list(product(positive,negative))
    if not pairs:return None
    # Lower predicted fitness is the stronger dependency. Award half credit to exact ties.
    return mean(1. if p<n else .5 if p==n else 0. for p,n in pairs)


def audit(study):
    with (study/'audited_donor_metadata.csv').open() as f:
        unknown={r['id'] for r in csv.DictReader(f) if r['KnownBroadModel']=='False'}
    files=[study/'project_forecasts.npz',study/'weke/native-forecasts.npz']
    with np.load(files[0]) as p,np.load(files[1]) as w:
        ids,gs,methods=list(p['ids']),list(p['genes']),list(p['methods'])
        wd,wg=list(w['ids']),list(w['genes']);we=w['original_effect']
        use=['anchored_433','static_433','raw_broad_neighbors','negative_own_log_tpm']
        fitness=p['fitness'];bank={name:fitness[methods.index(name)] for name in use}
    files.append(study/'audited_donor_metadata.csv')
    base=study/'published';summary={};max_error=0.
    for endpoint,report in [('displayed','figure_scores.json'),('negative','signed_figure_scores.json')]:
        measurement=base/('figure3c_'+endpoint+'.csv');files.append(measurement)
        with measurement.open() as f:records=list(csv.DictReader(f))
        axis={r['PDO'].replace('PCA','MSK-PCa'):r for r in records}
        samples=[i for i in axis if i in ids and i in wd]
        genes=[g for g in records[0] if g in gs and g in wg and all(np.isfinite(we[wd.index(i),wg.index(g)]) for i in samples)]
        ref=json.loads((study/report).read_text())['cohorts']
        for cohort,roster,key in [('all',samples,'all_weke_effect'),('conservative',[i for i in samples if i in unknown],'no_identified_broad_model_weke_effect')]:
            block={};total=0;evaluable=[]
            for g in genes:
                labs=[float(axis[i][g]) if axis[i][g] else float('nan') for i in roster]
                pos=sum(y==1 for y in labs);neg=sum(y==0 for y in labs)
                if pos and neg:evaluable.append(g);total+=pos*neg
            for name in [*use,'weke_effect']:
                gene_auc=[]
                for g in evaluable:
                    labs=[float(axis[i][g]) if axis[i][g] else float('nan') for i in roster]
                    scores=[we[wd.index(i),wg.index(g)] if name=='weke_effect' else bank[name][ids.index(i),gs.index(g)] for i in roster]
                    if not np.isfinite(scores).all():raise ValueError('Missing score on eligible common genes')
                    gene_auc.append(gene_pairs(labs,scores))
                estimate=mean(gene_auc)
                if genes!=ref[key]['target_symbols'] or roster!=ref[key]['ids']:raise AssertionError('Panel axes differ')
                error=abs(estimate-ref[key]['methods'][name]['macro_gene_auc']);max_error=max(error,max_error)
                if error>1e-12:raise AssertionError((endpoint,cohort,name,error))
                block[name]=estimate
            summary[endpoint+'_'+cohort]=dict(donors=len(roster),ids=roster,targets=len(genes),evaluable_genes=evaluable,
                    cross_donor_pairs=total,gene_macro_auroc=block)
    out=dict(implementation='All displayed-positive × displayed-negative donor pairs within each gene; lower fitness wins; split ties; equal weight per evaluable gene.',
             methods_compared=5,evaluations=20,max_abs_error_vs_rank_implementation=max_error,
             source_checksums={str(f.relative_to(study)):sha256(f.read_bytes()).hexdigest() for f in files},panels=summary)
    dest=base/'direct_pair_auroc.json';dest.write_text(json.dumps(out,indent=2)+'\n')
    print(max_error)
    for k,r in summary.items():print(k,len(r['evaluable_genes']),r['cross_donor_pairs'],[round(x,6) for x in r['gene_macro_auroc'].values()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);audit(p.parse_args().study)
