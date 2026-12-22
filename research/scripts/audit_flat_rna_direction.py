"""Audit direction and missingness on aligned early RNA windows across previously scored studies."""
import argparse
from bisect import bisect_left
from hashlib import sha256
import math
from pathlib import Path

from fit_flat_rna_precursor import FOCUS
from native_rna_coverage import RESULTS, read, write

T0_SERIES = ['GSE69822','GSE53405','GSE6784','GSE33538']
MINUTES = [30,60,120]


def aligned(times,values,minute):
    if len(times)!=len(values) or len(set(times))!=len(times) or list(times)!=sorted(times):
        raise ValueError('Contrast and increasing source clock must align')
    j = bisect_left(times,minute)
    if j<len(times) and times[j]==minute:
        return values[j]
    if not 0<j<len(times) or values[j-1] is None or values[j] is None:
        return None
    fraction = (minute-times[j-1])/(times[j]-times[j-1])
    return values[j-1]*(1-fraction)+values[j]*fraction


def window_mean(times,values):
    # Integrate all observed internal knots and interpolate only the 30/120-minute boundaries.
    window = [30,*[t for t in times if 30<t<120],120]
    levels = [aligned(times,values,t) for t in window]
    if any(x is None for x in levels):
        return None
    return sum((t2-t1)*(v2+v1)/2 for t1,t2,v1,v2 in zip(window,window[1:],levels,levels[1:]))/90


def agreement(values,threshold):
    measurements = [v for v in values if v is not None]
    if not measurements:
        return 'unmeasured'
    if not all(math.isfinite(x) for x in measurements) or threshold<=0:
        raise ValueError('Invalid contrasts or direction threshold')
    up = sum(v>=threshold for v in measurements)
    down = sum(v<=-threshold for v in measurements)
    if up and down:
        return 'opposite directions'
    if up>=3:
        return 'shared increase'
    if down>=3:
        return 'shared decrease'
    return 'insufficient agreement'


def run():
    files = {s:RESULTS/('flat90_'+s.lower()+('_protocol_score.json.gz' if s in ('GSE33538','GSE14987')
                                               else '_score.json.gz')) for s in [*T0_SERIES,'GSE14987']}
    files['E-MTAB-5370'] = RESULTS/'flat90_nuclear_challenge_score.json.gz'
    reports = {s:read(path) for s,path in files.items()}
    rows = {}
    for gene in FOCUS:
        observations = {}
        for s in T0_SERIES:
            r = reports[s]
            values = r['observed_log2'][gene] if s=='GSE33538' else r['genes'][gene]['observed_log2']
            observations[s] = dict(registered_minutes=r['minutes'],registered_log2=values,
                                   aligned_log2=[aligned(r['minutes'],values,t) for t in MINUTES],
                                   mean_30_120_log2=window_mean(r['minutes'],values))
        directional = {}
        for threshold in (.05,.1):
            directional[str(threshold)] = dict(by_minute=[agreement([v['aligned_log2'][i] for v in observations.values()],
                                                                     threshold) for i in range(len(MINUTES))],
                                               mean_30_120=agreement([v['mean_30_120_log2'] for v in observations.values()],threshold))
        nuclear = reports['E-MTAB-5370']['genes'][gene]
        rows[gene] = dict(own_t0=observations,directional=directional,paired_contexts={
            'GSE14987_120min':reports['GSE14987']['observed_log2'][gene][-1],
            'E-MTAB-5370_nuclear_30min':nuclear['observed_log2'] if nuclear['primary'] else None})
    return dict(status='retrospective descriptive assessment, no model parameters fitted',minutes=MINUTES,
                own_t0_series=T0_SERIES,minimum_concordant_series=3,thresholds_log2=[.05,.1],
                source_sha256={s:sha256(p.read_bytes()).hexdigest() for s,p in files.items()},genes=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    write(p.parse_args().output,run())
