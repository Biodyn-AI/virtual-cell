"""Fit effective RNA birth responses to CDK4/6 inhibition in three MCF10A donor cultures."""
import csv
import gzip
from math import exp,isclose,isfinite,log,log2,sqrt
from pathlib import Path
from statistics import median
import sys

from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha

PLAN=ROOT/'docs/PALBOCICLIB_RNA_TRANSFER_PROTOCOL.md'
FIT=RESULTS/'palbociclib_gene_synthesis_fit.json.gz'


def serial_fraction(hours,half_hours):
    require(isfinite(hours) and hours>=0 and isfinite(half_hours) and half_hours>0,'Invalid elapsed time or RNA half-life')
    k=log(2)/half_hours
    a=1./8
    if isclose(k,a,rel_tol=1e-9):
        return 1-(1+a*hours)*exp(-a*hours)
    return 1-(k*exp(-a*hours)-a*exp(-k*hours))/(k-a)


def estimate_factor(trends,half_hours):
    require(set(trends)=={1,2,3},'Require three independent donor collections')
    if min(map(len,trends.values()))<2:
        return dict(full=1.,shrunk=1.,reason='fewer than two eligible training clocks in one or more cultures')
    median_change=[median(v.values()) for v in trends.values()]
    if not (all(y>0 for y in median_change) or all(y<0 for y in median_change)):
        return dict(full=1.,shrunk=1.,reason='direction differs across cultures')
    by_culture=[median(1+(2**v-1)/serial_fraction(t,half_hours) for t,v in study.items()) for study in trends.values()]
    factor=min(16.,max(1/16,median(by_culture)))
    return dict(full=factor,shrunk=sqrt(factor),unbounded=median(by_culture),culture_estimates=by_culture,reason='eligible')


def calibration(folder):
    assay_path=RESULTS/'ccne2_medium_release_external_score.json.gz'
    audit_path=RESULTS/'ccne2_medium_release_featurecount_review.json.gz'
    rates_path=RESULTS/'flat90_turnover_bound_diagnostic.json.gz'
    chase_path=RESULTS/'human_rna_chase_turnover_fit.json.gz'
    matrix=folder/'GSE173509_GEO_raw_counts.txt.gz'
    assay=read_json(assay_path);audit=read_json(audit_path)
    require(sha(matrix)==assay['matrix_sha256']==audit['source_sha256'][matrix.name] and len(audit['assigned_sample_counts'])==31,
            'Training matrix differs from audited source')
    symbols={label:g for g,(_,label) in assay['target_identities'].items()}
    symbols['MYC']='MYC'
    half=read_json(rates_path)['half_life_minutes']
    roster=read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids']
    half={**{g:half[g] for g in roster},'MYC':read_json(chase_path)['genes']['MYC']['half_native_min']}
    observations={g:{r:{} for r in (1,2,3)} for g in half}
    factors=assay['factors']['median_ratio']
    with gzip.open(matrix,'rt') as stream:
        reader=csv.reader(stream,delimiter='\t');cols=next(reader)[2:]
        require(cols==assay['sample_columns'],'Incorrect training column order')
        seen=set()
        for row in reader:
            if row[0] not in symbols:
                continue
            g=symbols[row[0]]
            require(g not in seen,'Duplicate donor gene '+g);seen.add(g)
            counts=[int(v) for v in row[2:]]
            for rep in (1,2,3):
                for t in (9,12,15):
                    treated=cols.index(f'replicate{rep}-{t}h CDK4/6i')
                    vehicle=cols.index(f'replicate{rep}-{t}h DMSO')
                    if min(counts[treated],counts[vehicle])>=10:
                        observations[g][rep][t]=log2((counts[treated]/factors[treated])/(counts[vehicle]/factors[vehicle]))
    require(seen==set(symbols.values()),'Donor RNA row missing')
    fitted={g:dict(**estimate_factor(observations[g],h/60),half_minutes=h,donor_log2=observations[g]) for g,h in half.items()}
    return dict(genes=fitted,lag_hours=8.,training_hours=[9,12,15],dose_uM=1.,
                source_sha256={p.name:sha(p) for p in (matrix,assay_path,audit_path,rates_path,chase_path,PLAN,Path(__file__))})


if __name__=='__main__':
    save(FIT,calibration(Path(sys.argv[1])))
