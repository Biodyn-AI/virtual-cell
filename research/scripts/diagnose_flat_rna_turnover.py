"""Test a necessary fixed-turnover bound using archived own-baseline RNA responses."""
import argparse
import math
from pathlib import Path
from hashlib import sha256

from fit_flat_rna_promoters import development_targets
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.flat_rna_promoters import constitutive_rates

COHORTS = ['GSE24391','GSE254479','GSE69822','GSE53405','GSE6784']


def steepest_excess(minutes, log2, half_life_min, *, dilution_min=None, upper=None):
    # Nonnegative births imply m(t2) >= m(t1) * 2**(-dt/half_life).
    # Optional lower-before and upper-after values require that even the
    # most conservative comparison between libraries declines too rapidly.
    upper = log2 if upper is None else upper
    best = None
    for i,earlier in enumerate(log2):
        if earlier is None:
            continue
        for j in range(i+1,len(minutes)):
            if upper[j] is None:
                continue
            elapsed = minutes[j]-minutes[i]
            decay = earlier-upper[j]
            dilution = elapsed/dilution_min if dilution_min else 0.
            limit = elapsed/half_life_min + dilution
            excess = max(0.,decay-limit)
            if best is None or excess>best['excess_log2']:
                best = dict(interval_minutes=[minutes[i],minutes[j]],decline_log2=decay,maximum_decline_log2=limit,
                            excess_log2=excess,largest_compatible_half_life_min=elapsed/(decay-dilution) if decay>dilution else None)
    return best


def run(array_archive):
    from score_flat90_transfer import REG, read_exon
    from score_exon_rna_transfer import CONFIG
    registration = read(REG)
    panel = development_targets()
    parent,_ = combined_model()
    coordinates = constitutive_rates(parent,panel)
    half_lives = {g:math.log(2)/(60*c[2]) for g,c in coordinates.items()}
    archives = {}
    inputs = {}
    for series in COHORTS:
        path = RESULTS/('flat90_'+series.lower()+'_score.json.gz')
        inputs[path.name] = sha256(path.read_bytes()).hexdigest()
        archives[series] = read(path)
    # Cohort selection uses the two already-published stage II losses only.
    failing = set(panel)-{'CDH1'}
    for series in ('GSE69822','GSE53405'):
        record = archives[series]
        curves = read(RESULTS/('flat90_'+series.lower()+'_refinement.json.gz'))['models']['flat90_transient']
        failing &= {g for g,r in record['genes'].items() if all(v is not None for v in r['observed_log2']) and
                    sum(abs(math.log2(p)-v)-abs(v) for p,v in zip(curves[g]['rna_fold'],r['observed_log2']))>=0}
    if len(failing)!=16:
        raise ValueError('Historical recurrent miss subgroup no longer replays')

    cohort_rows = {}
    for series,record in archives.items():
        minutes = record['minutes']
        # Restrict Köberlin to the prespecified clean pre-DMSO comparison.
        if series=='GSE254479':
            minutes = minutes[:2]
        forecasts = read(RESULTS/('flat90_'+series.lower()+'_refinement.json.gz'))['models']['flat90_transient']
        array_labels = None
        if series in ('GSE24391','GSE53405'):
            replay,_,array_labels,_ = read_exon(array_archive,registration,series)
            if any(replay[g] != r['observed_log2'] for g,r in record['genes'].items()):
                raise ValueError('Archived array gene response failed exact replay')
            inputs[series+'_series_matrix.txt.gz'] = CONFIG[series][4]
        entries = {}
        for g in sorted(set(panel)-{'CDH1'}):
            measured = record['genes'][g]
            observed = measured['observed_log2'][:len(minutes)]
            half_life = half_lives[g]
            simulated = [math.log2(v) for v in forecasts[g]['rna_fold'][:len(minutes)]]
            if steepest_excess(minutes,simulated,half_life)['excess_log2']>1e-6:
                raise ValueError('Full-cell RNA trajectory violates nonnegative birth bound for '+g)
            row = dict(own_T0=steepest_excess(minutes,observed,half_life),
                       illustrative_12h_dilution=steepest_excess(minutes,observed,half_life,dilution_min=720))
            counts = measured.get('counts',measured.get('raw_counts'))
            if counts is not None:
                samples = record['source'].get('minutes',record['source'].get('elapsed_minutes'))
                factors = record['source']['size_factors']
                norm = [[value/f for value,f,t in zip(counts,factors,samples) if t==minute] for minute in minutes]
                lower = [math.log2(min(a)) if min(a)>0 else None for a in norm]
                upper = [math.log2(max(a)) if max(a)>0 else None for a in norm]
                row['conservative_replicates'] = steepest_excess(minutes,lower,half_life,upper=upper)
            if array_labels is not None:
                curves = [curves[g] for curves in array_labels.values() if g in curves]
                minimum = [min(v) if all(x is not None for x in v) else None for v in zip(*curves)]
                maximum = [max(v) if all(x is not None for x in v) else None for v in zip(*curves)]
                row['conservative_replicates'] = steepest_excess(minutes,minimum,half_life,upper=maximum) if curves else None
            entries[g] = row
        cohort_rows[series] = entries
    groups = {}
    for cohort,entries in cohort_rows.items():
        groups[cohort] = {}
        for label,genes in [('all_resolved',half_lives.keys()-{'CDH1'}),('recurrent_misses',failing)]:
            summary = {}
            for method in ['own_T0','illustrative_12h_dilution','conservative_replicates']:
                eligible = sorted(g for g in genes if entries[g].get(method) is not None)
                summary[method] = dict(n=len(eligible),above_0p10=sorted(g for g in eligible if entries[g][method]['excess_log2']>.1),
                                      above_0p25=sorted(g for g in eligible if entries[g][method]['excess_log2']>.25))
            groups[cohort][label] = summary
    return dict(model='fixed native mRNA loss and nonnegative synthesis',sources_sha256=inputs,
                half_life_minutes=half_lives,recurrent_misses=sorted(failing),measurements=cohort_rows,groups=groups)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--array-archive',type=Path,required=True)
    write(RESULTS/'flat90_turnover_bound_diagnostic.json.gz',run(p.parse_args().array_archive))
