"""Static audit of the four private, authenticated, whitelisted sources only."""
import collections
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path

ROOT = Path('/home/ubuntu/virtual-human-cell')
HEADERS = ['Sample_number', 'Condition', 'Sample_name', 'Replicate', 'Time',
           'Number_samples', 'Number_experimental_samples', 'Metabolomics_replicates',
           'Protein_replicates', 'Arrange_columns', 'Remove_metabolite_if_x%_samples_<=_10000',
           'Remove_metabolite_if_>_exp_samples/reps_is_0', 'Dilution_curve (largest to smallest)',
           'Number_blanks_run', 'File_name']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    os.sched_setaffinity(0, {0})
    acquisition = ROOT/'results/hillis_protocol_source_acquisition_v1.json'
    receipt = json.loads(acquisition.read_text())
    if not receipt['passed'] or receipt['nonwhitelisted_members_opened'] != 0:
        raise ValueError('Successful whole-source authentication/whitelist required')
    archive = Path(receipt['archive_private_path'])
    if archive.stat().st_size != 1645999 or sha(archive) != 'cadf79f52f67b71939650efebb44551dda9c32b8a894b1b15e06b3152e2e00a1':
        raise ValueError('Publisher whole archive changed')
    records = receipt['selected_members_opened']; datasets = []; methods = None; packages = None
    for record in records:
        path = Path(record['private_path'])
        if path.stat().st_size != record['bytes'] or sha(path) != record['SHA256']:
            raise ValueError('Selected source bytes changed')
        if path.suffix == '.csv':
            # Headers were already inspected prospectively. All15 fields are
            # sample IDs, conditions, timing, replicate counts or QC settings;
            # there are no measured-response columns in either selected file.
            reader = csv.DictReader(io.StringIO(path.read_bytes().decode('utf-8-sig')))
            if reader.fieldnames != HEADERS: raise ValueError('Unreviewed metadata schema; rows remain closed')
            rows = list(reader)
            if len(rows) != 24 or [r['Sample_number'] for r in rows] != list(map(str, range(1, 25))):
                raise ValueError('Metadata sample-index layout changed')
            experimental = rows[:21]; controls = rows[21:]
            datasets.append({'source': record['member'], 'SHA256': record['SHA256'],
                'UTF8_BOM_present': path.read_bytes().startswith(b'\xef\xbb\xbf'),
                'sample_rows': len(rows), 'protocol_configuration_first_row': {key: rows[0][key] for key in HEADERS[5:]},
                'experimental_condition_counts': dict(collections.Counter(r['Condition'] for r in experimental)),
                'metadata_Time_values': sorted({r['Time'] for r in rows}),
                'experimental_sample_mapping': [{key: r[key] for key in HEADERS[:5]} for r in experimental],
                'dilution_control_rows': [{key: r[key] for key in HEADERS[:5]} for r in controls]})
        elif path.name.endswith('.Rmd'):
            methods = path
        elif path.name == '00_packages.R':
            packages = path
    if len(datasets) != 2 or methods is None or packages is None: raise ValueError('Exact four-source record incomplete')
    lines = methods.read_text().splitlines()
    def evidence(fragment):
        found = [index+1 for index, line in enumerate(lines) if fragment in line]
        if not found: raise ValueError('Reviewed source marker absent: '+fragment)
        return found
    audit = {'schema': 'vhcell.hillis_protocol_metadata_audit.v1', 'passed': True,
        'audited_UTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'acquisition_receipt_SHA256': sha(acquisition), 'whole_archive_SHA256': sha(archive),
        'opened_source_members': [r['member'] for r in records], 'metadata_rows_inspected_after_header_confirmation': 48,
        'datasets': datasets,
        'source_method_evidence_lines': {
            'positional_metadata_names': evidence('names.samples <- metadata$Sample_name'),
            'numeric_NA_to_zero': evidence('df_trusted2[is.na'),
            'low_intensity_all_experimental_columns': evidence('rowSums(df_trusted2[, 1:exp_samples] < 10000)'),
            'zero_count_filter': evidence('rowSums(df_low_removed[, 1:exp_samples] == 0)'),
            'actual_dilution_threshold_0_65': evidence('$r >= 0.65'),
            'dilution_threshold_prose_0_7': evidence('correlation coefficient (r) < 0.7'),
            'whole_protein_rep_column_assignment': evidence('protein_reps = metadata$Protein_replicates'),
            'protein_averaging': evidence('rowMeans(matrix(dc_conc'),
            'relative_protein_max_reference': evidence('dc_norm <- dc_avg/dc_max'),
            'control_first_replicate_columns': evidence('ctrl_avg <- df_prot_norm[,1:metab_reps]'),
            'control_mean_division': evidence('(df_ctrl_norm[,(exp_samples+1)])')},
        'interpretation': {
            'layout': 'Each file has7condition groups of3 declared metabolomics technical replicates, followed by3 dilution controls. Both layouts and72h Time values match. Filename dates do not establish independent biological experiments or paired aliquots.',
            'timing': 'Literal condition labels distinguish EGF24h/48h and Erlo/BYL combinations, but72h Time remains constant. Drug identity/dose, exposure chronology, culture medium and cell-type linkage require primary protocol evidence, not label expansion.',
            'preprocessing': 'Numeric conversion failures/NA become0. All21experimental columns determine whether fewer than50percent are strictly below10000 and whether at most3 are0. Dilution Pearson-correlation code retains r>=0.65, despite0.7prose. Selected metadata declares no blanks.',
            'protein_and_control_observable': 'Metabolite intensities are divided by each condition protein mean relative to the maximum protein mean; each normalizer is repeated over3technical replicates. Each metabolite is then divided by its first3DMSO normalized values mean. Final observable is a relative protein/control-normalized abundance, not flux, absolute concentration, per-cell amount or mmol/gDW/h.',
            'global_max_cancellation': 'The common maximum-protein factor cancels algebraically from the final per-metabolite control ratio, although it remains in protein-only exports. It must not be called unavoidable heldout leakage in the final ratio.',
            'leakage': 'For predictive evaluation, global intensity/zero filtering uses all experimental responses, including any future heldout conditions. Freeze a prospective QC/feature policy and define control normalization/calibration roles before response access. Independent biological units and dilution-pool provenance are unresolved.',
            'source_execution_limits': 'Protein replicate count is assigned the entire metadata column rather than its first scalar cell; exact R coercion/warnings are untested. Dependencies are unversioned, package helper can install/update Bioconductor, and no R was installed/run. Source QC exclusion of an analyte is not evidence of its biological absence.'},
        'closed_data_members': 'All *_df/*_dc/analyzed tables, figures and nested archives remain unopened; only their enclosing compressed archive is retained privately.',
        'reuse_grant': 'Unresolved OSF file/code license; main-paper license is not a source-code grant. No downloaded source is adopted, executed or redistributed.',
        'network_requests_in_analysis': 0, 'R_or_model_or_response_analysis_calls': 0,
        'audit_code_SHA256': sha(__file__)}
    out = ROOT/'results/hillis_protocol_metadata_audit_v1.json'
    with out.open('x') as stream: json.dump(audit, stream, indent=2); stream.write('\n')
    print(json.dumps({'receipt': str(out), 'SHA256': sha(out), 'bytes': out.stat().st_size}))


if __name__ == '__main__': main()
