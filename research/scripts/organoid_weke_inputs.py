"""Assemble RNA-only WEKE queries and trace reference exclusions by current patient ID."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from organoid_trplet_score import axis_map


def prepare(root, destination):
    studies = root / 'analyses'
    current = studies / '2026-12-05-organoid-recipient-current36'
    adherent = studies / '2026-12-05-organoid-adherent-transfer'
    metadata = root / 'source-archives/2026-12-05-broad-organoid-cohort-metadata'
    model_donor = json.loads((metadata / 'depmap_model_metadata.json').read_text())['PatientID']
    model_donor = {model: donor for model, donor in model_donor.items() if isinstance(donor, str) and donor.strip()}
    rows = pd.read_csv(adherent / 'roster.csv').set_index('ModelID', verify_integrity=True)
    with np.load(adherent/'query.npz') as a:
        genes = a['genes']; adherent_ids = a['ids']; samples = [a['tpm']]
    with np.load(current/'training.npz') as b, np.load(studies/'2026-11-30-organoid-assay/queries.npz') as q:
        np.testing.assert_array_equal(genes, q['genes']); b_ids = b['ids']; b_patients = b['groups']; out_genes = b['genes']
        samples.append(np.exp2(q['expr'][axis_map(q['ids'], b_ids)].astype(float)) - 1)
    lookup = pd.read_csv(metadata/'broad94_current_donor_crosswalk.csv').set_index('ManuscriptModelID', verify_integrity=True)
    np.testing.assert_array_equal(lookup.loc[b_ids, 'PatientID'].to_numpy(str), b_patients)
    with np.load(current/'sanger_return_forecast.npz') as f, np.load(studies/'2026-11-30-organoid-fitness/org_inputs.npz') as s:
        np.testing.assert_array_equal(genes, s['genes']); s_ids = f['ids']; s_patients = f['patients']; s_tissues = f['tissue']
        indices = axis_map(s['ids'], s_ids); np.testing.assert_array_equal(s['patient'][indices], s_patients)
        samples.append(np.exp2(s['expr'][indices].astype(float)) - 1)
    cross = pd.read_csv(metadata/'sanger_passport_to_current_broad_patient.csv', keep_default_na=False)
    cross = cross[cross.SangerPatientID.isin(s_patients) & cross.PatientID.ne('')]
    passport = pd.read_csv(studies/'2026-11-30-fitness-transfer/models.csv').set_index('model_id', verify_integrity=True).loc[s_ids]
    named = set(passport.BROAD_ID.dropna()) & set(model_donor)
    linked_sanger_patients = set(cross.PatientID) | {model_donor[m] for m in named}
    excluded_donors = set(rows.loc[adherent_ids, 'PatientID']) | set(b_patients) | linked_sanger_patients
    excluded = set(adherent_ids) | set(b_ids) | set(lookup.loc[b_ids, 'ModelID']) | named
    excluded.update(m for m, donor in model_donor.items() if donor in excluded_donors)
    ids = np.array([f'{c}/{m}' for c, axis in [('adherent', adherent_ids), ('broad', b_ids), ('sanger', s_ids)] for m in axis])
    destination.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(destination/'queries.npz', genes=genes, ids=ids, rna=np.vstack(samples), out_genes=out_genes,
                        known_models=np.array(sorted(model_donor)), excluded_models=np.array(sorted(excluded)))
    patients = np.r_[rows.loc[adherent_ids, 'PatientID'].to_numpy(str), b_patients, s_patients]
    tissues = np.r_[rows.loc[adherent_ids, 'tissue'].to_numpy(str), lookup.loc[b_ids, 'OncotreeLineage'].to_numpy(str), s_tissues]
    sanger_mapped = set(cross.SangerPatientID) | set(passport.loc[passport.BROAD_ID.isin(named),'patient_id'])
    details = dict(cohort_patients=dict(zip(ids.tolist(), patients.tolist())), cohort_tissues=dict(zip(ids.tolist(), tissues.tolist())),
                   sanger_donors=len(set(s_patients)), sanger_donors_with_link=len(sanger_mapped), linked_sanger_broad_patients=sorted(linked_sanger_patients),
                   current_model_ids=len(model_donor), blocked_reference_patients=sorted(excluded_donors), blocked_reference_models=sorted(excluded))
    (destination/'query-overlap.json').write_text(json.dumps(details, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path); parser.add_argument('destination', type=Path)
    prepare(**vars(parser.parse_args()))
