"""Predict early MCF10A EGF RNA folds using the independently tested empirical comparator."""
import argparse
import json
from math import isfinite
from pathlib import Path

from score_flat90_reserve import zeisel_linear
from score_flat90_transfer import REG, RESULTS, read_json, verified

ZEISEL_SHA = '24e54efa7e92061d8dec00b1cd6c6c418f4640c35195b2eca2bc752edb201fa3'
REGISTRATION_SHA = '88050c69f909979e87304e5ad7e9b2b0ef63ded773ab9d2aff866fc8a440fb36'


def predict(minutes,genes=None):
    if not minutes or any(not isfinite(t) or t<0 or t>480 for t in minutes) or sorted(set(minutes))!=list(minutes):
        raise ValueError('Use increasing, distinct times between 0 and 480 minutes')
    observations = read_json(verified(RESULTS,'flat90_gse24391_score.json.gz',ZEISEL_SHA))
    registry = read_json(verified(RESULTS,REG.name,REGISTRATION_SHA))['genes']
    supported = sorted(g for g,r in registry.items() if not r['quarantine'])
    chosen = supported if genes is None else list(genes)
    if not chosen or len(set(chosen))!=len(chosen) or not set(chosen).issubset(supported):
        raise ValueError('Requested gene is missing, duplicated or identity-quarantined')
    predictions = {}
    for gene in chosen:
        observed = observations['genes'][gene]['observed_log2']
        fallback = any(v is None for v in observed)
        predictions[gene] = dict(ensembl_gene_id=registry[gene]['id'],
            source='24 h training ramp' if fallback else 'GSE24391 half-amplitude time interpolation',
            fold=[zeisel_linear(observations['minutes'],observed,t,registry[gene]['train_log2']) for t in minutes])
    return dict(cell_line='MCF10A',ligand='EGF',denominator='own time zero',minutes=list(minutes),genes=predictions,
                excluded={g:r['quarantine'] for g,r in registry.items() if r['quarantine']},
                validation_studies=['GSE69822','GSE53405'],dose_dependence_estimated=False,
                development_sha256=ZEISEL_SHA,registration_sha256=REGISTRATION_SHA)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes',type=float,nargs='+',required=True)
    parser.add_argument('--genes',nargs='+')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report=json.dumps(predict(args.minutes,args.genes),indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(report)
    else:
        print(report,end='')
