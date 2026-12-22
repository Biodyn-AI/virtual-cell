"""Replay the selected FOXO3 target and overall panel across two previously opened study protocols."""
import argparse
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean

from forecast_flat_rna_scenarios import MINUTES
from native_rna_coverage import RESULTS, read, write


def compare(genes,roster,clock,observed,reference):
    indices=[MINUTES.index(t) for t in clock[1:]]
    errors={g:mean(abs(log2(genes[g][reference][i])-y) for i,y in zip(indices,observed[g][1:])) for g in roster}
    return dict(n=len(roster),mae=mean(errors.values()),foxo3_mae=errors['FOXO3'],
                foxo3_log2=[log2(genes['FOXO3'][reference][i]) for i in indices])


def audit():
    paths = {'parent':RESULTS/'flat90_new_protocol_parent.json.gz','suppression':RESULTS/'foxo3_suppression_protocol_grid.json.gz',
             'turnover':RESULTS/'foxo3_turnover_protocol_grid.json.gz'}
    curves = {k:read(v) for k,v in paths.items()}
    output={}
    for series in ('GSE14987','GSE33538'):
        receipt=read(RESULTS/('flat90_'+series.lower()+'_protocol_score.json.gz'))
        original=receipt['central']['summaries']['resolved']
        roster=original['genes']
        rows={}
        for name,report in curves.items():
            scores=[]
            for scenario in report['scenarios']:
                if series in scenario['series']:
                    scored=compare(scenario['genes'],roster,receipt['minutes'],receipt['observed_log2'],receipt['reference'])
                    scores.append(dict(withdrawal_h=scenario['withdrawal_h'],dose_ng_ml=scenario['dose_ng_ml'],**scored))
            center=[r for r in scores if [r['withdrawal_h'],r['dose_ng_ml']]==receipt['central_preparation']]
            if len(center)!=1 or (name=='parent' and abs(center[0]['mae']-original['mae']['parent'])>1e-12):
                raise ValueError('Original protocol or score did not reproduce')
            rows[name]=dict(central=center[0],scenarios=scores)
        output[series]=dict(reference=receipt['reference'],minutes=receipt['minutes'],measured_foxo3=receipt['observed_log2']['FOXO3'],
                            constant_mae=original['mae']['no_change'],constant_foxo3_mae=receipt['central']['losses']['FOXO3']['no_change'],models=rows)
    return dict(status='retrospective for FOXO3 selection and refinement',forecast_sha256={k:sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},studies=output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    write(parser.parse_args().output,audit())
