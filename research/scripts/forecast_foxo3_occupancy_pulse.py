"""Propagate the registered FOXO3 polymerase occupancy pulse into a prospective stock comparison."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from fit_flat_rna_precursor import checked, forced_mature
from native_rna_coverage import RESULTS, write
from score_flat90_pol2 import region_curve

SOURCE_SHA = 'ebc46004b363a995db82b5072461e4f528935795ca9b6630e43bd9e50557868b'
BOUND_SHA = '442196553b340f03fbf80cda09bbf7227aca428907ab65d7c9487b382215df8d'
TARGET_MINUTES = [0,30,90,180]


def pulse_stock(log_input,half_time,continuation):
    if continuation not in ('persist','recover_by_90') or not np.isfinite(half_time) or half_time<=0:
        raise ValueError('Invalid registered continuation or half-time')
    grid = [0,20,30,60,90,180]
    final = 2**log_input[-1] if continuation=='persist' else 1.
    input_fold = np.interp(grid,[0,20,60,90,180],[*np.exp2(log_input),final,final])
    stock = forced_mature(grid,input_fold,np.log(2)/half_time)
    return np.log2(stock[[grid.index(t) for t in TARGET_MINUTES]]).tolist()


def register():
    source = checked(RESULTS/'flat90_pol2_score.json.gz',SOURCE_SHA)
    bounds = checked(RESULTS/'foxo3_clearance_bounds.json.gz',BOUND_SHA)
    lifetimes = {'native':bounds['native_minutes'],'bound':bounds['cohorts']['GSE33538']['largest_compatible_half_life_min']}
    normalization = {'library':source['library_tags'],'bin':source['genome_bin_size_factors']}
    scenarios = []
    primary = None
    for region,scale,omit,rate,continuation in product(('early_body','full_body'),normalization,[None,*range(6)],
                                                       lifetimes,('persist','recover_by_90')):
        observed = region_curve(source['region_counts']['FOXO3'][region],normalization[scale],10,omit=omit)
        if scale=='library' and omit is None and observed!=source['observed_log2'][region]['FOXO3']:
            raise ValueError('Original polymerase contrast failed replay')
        predicted = pulse_stock(observed,lifetimes[rate],continuation)
        scenarios.append(dict(region=region,normalization=scale,omitted=source['libraries'][omit] if omit is not None else None,
                              half_time_min=lifetimes[rate],after_60=continuation,input_log2=observed,stock_log2=predicted))
        if (region,scale,omit,rate,continuation)==('early_body','library',None,'native','persist'):
            primary = predicted
    stack = np.asarray([s['stock_log2'] for s in scenarios])
    return dict(series='E-MTAB-9881',gene='FOXO3',minutes=TARGET_MINUTES,donor_series='GSE94062',
                donors=source['libraries'],primary_log2=primary,sensitivity_min_log2=np.min(stack,axis=0).tolist(),
                sensitivity_max_log2=np.max(stack,axis=0).tolist(),scenarios=scenarios,pol2_sha256=SOURCE_SHA,
                turnover_bounds_sha256=BOUND_SHA,protocol_sha256=sha256((RESULTS.parent/'docs/FOXO3_OCCUPANCY_PULSE.md').read_bytes()).hexdigest())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    write(p.parse_args().output,register())
