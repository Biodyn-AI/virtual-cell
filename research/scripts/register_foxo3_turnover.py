"""Freeze the FOXO3 source bounds and directly borrowed external mature-RNA comparator."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from diagnose_flat_rna_turnover import steepest_excess
from native_rna_coverage import RESULTS, read, write
from score_flat90_protocol_challenge import REGISTRATION, read_signals


def empirical_external(trials,minutes):
    means,contributors = [],[]
    for t in minutes:
        valid = [s for s,r in trials.items() if r['registered_minutes'][0]<=t<=r['registered_minutes'][-1]]
        if not valid:
            raise ValueError('No sampled donor clock covers '+str(t))
        means.append(float(np.mean([np.interp(t,trials[s]['registered_minutes'],trials[s]['registered_log2']) for s in valid])))
        contributors.append(valid)
    return dict(gene='FOXO3',series='E-MTAB-9881',minutes=minutes,mean_log2=means,contributors=contributors)


def run(matrix):
    reg = read(REGISTRATION)['studies']['GSE33538']
    observed = read(RESULTS/'flat90_gse33538_protocol_score.json.gz')
    if sha256(matrix.read_bytes()).hexdigest()!=observed['matrix_sha256'] or reg['scale']!='log2':
        raise ValueError('Expected the signed log₂-array scheme')
    probes = observed['used_probes']['FOXO3']
    if len(probes)!=1 or list(map(len,reg['samples']))!=[2,2,2,2]:
        raise ValueError('Expected one specific FOXO3 probe and two biological samples per time')
    signal = read_signals(matrix,reg,probes)[probes[0]]
    pairs = np.asarray(signal).reshape(4,2)
    pooled = pairs.mean(axis=1)
    if not np.allclose(pooled-pooled[0],observed['observed_log2']['FOXO3'],rtol=0,atol=1e-12):
        raise ValueError('FOXO3 raw probe failed prior group mean replay')
    other_path = RESULTS/'flat90_turnover_bound_diagnostic.json.gz'
    previous = read(other_path)
    h = previous['half_life_minutes']['FOXO3']
    bounds = {s:previous['measurements'][s]['FOXO3'].get('conservative_replicates') for s in
              ('GSE69822','GSE53405','GSE6784')}
    bounds['GSE33538'] = steepest_excess(reg['minutes'],pairs.min(axis=1),h,upper=pairs.max(axis=1))
    dilution = steepest_excess(reg['minutes'],pairs.min(axis=1),h,upper=pairs.max(axis=1),dilution_min=720)
    direction = RESULTS/'flat90_targeted_direction.json.gz'
    empirical = empirical_external(read(direction)['genes']['FOXO3']['own_t0'],[0,30,90,180])
    return dict(native_minutes=h,cohorts=bounds,gse33538_conservative_12h_dilution=dilution,
                gse33538_probe=probes[0],gse33538_source_log2=pairs.tolist(),external_empirical=empirical,
                source_sha256={'matrix':observed['matrix_sha256'],'earlier_bounds':sha256(other_path.read_bytes()).hexdigest(),
                               'direction':sha256(direction.read_bytes()).hexdigest()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args = p.parse_args()
    write(args.output,run(args.matrix))
