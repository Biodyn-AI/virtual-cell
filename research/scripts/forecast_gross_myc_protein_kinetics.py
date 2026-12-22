"""Seal matched EGF/PBS MYC protein forecasts before the Gross Level 4 endpoint is read."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulate_myc_protein_kinetics import (
    MODEL_DIGESTS, ROOT, SCENARIOS, integrate, make_rhs, record_protein_rna, selected_model,
)
from vhcell.preincubation import add_ligand_bolus, preincubate

HOURS = np.array([0, 1, 4, 8, 24, 48])
EGF_NM = 1.56


def forecast():
    parent = selected_model()
    report = dict(series='Gross et al. MCF10A Collection 1, LINCS Level 4 RPPA',
                  observer='Total c-Myc whole-cell, measured by author c-Myc antibody, modeled by nuclear cMyc',
                  hours=HOURS[1:].tolist(), preincubation_hours=18, egf_nM=EGF_NM,
                  preparation='No added modeled ligands for 18 h; 5% horse serum in experiment is not explicitly modeled',
                  primary='Ratio of treated protein to PBS protein at the same hour; no experimental time zero',
                  source_files_sha256={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in
                                      (Path(__file__),ROOT/'scripts/simulate_myc_protein_kinetics.py',
                                       ROOT/'src/vhcell/myc_protein_kinetics.py',ROOT/'src/vhcell/preincubation.py')},
                  models={})
    for scenario in SCENARIOS:
        _, rhs = make_rhs(parent, scenario)
        for rtol in (1.e-7, 1.e-9):
            # Both arms share the same prepared state for this variant. Only
            # added EGF differs. Existing extracellular and bound pools carry over.
            prepared = preincubate(rhs, 18*3600., rtol=rtol, atol=1.e-12).y[:,-1]
            arms = {}
            for arm, dose in [('PBS', 0.), ('EGF', EGF_NM)]:
                initial = add_ligand_bolus(rhs.species, prepared, 'E', dose)
                signal = integrate(rhs, initial, HOURS*60., rtol)
                arms[arm] = record_protein_rna(signal, rhs.species, HOURS*60.)
            ratio = np.asarray(arms['EGF']['protein_copies'][1:])/arms['PBS']['protein_copies'][1:]
            if rtol == 1.e-7:
                coarse_ratio = ratio
        precision = float(np.max(abs(np.log2(ratio/coarse_ratio))))
        if precision > .001:
            raise ValueError('Unresolved EGF/PBS MYC endpoint')
        report['models'][scenario] = dict(sbml_sha256=MODEL_DIGESTS[scenario], floating_states=len(rhs.species),
                                          egf_over_pbs_fold=ratio.tolist(), max_precision_difference_log2=precision,
                                          prepared_cMyc_copies=arms['PBS']['protein_copies'][0],
                                          prepared_free_EGF_nM=float(prepared[rhs.species.index('E')]),
                                          protein_copies_including_time_zero={a: row['protein_copies'] for a,row in arms.items()})
        print('Forecast complete',scenario,flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    path = parser.parse_args().out
    if path.exists():
        raise FileExistsError(path)
    predictions = forecast()
    with path.open('x') as stream:
        json.dump(predictions, stream, indent=2, allow_nan=False)
        stream.write('\n')
