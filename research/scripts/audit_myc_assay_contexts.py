"""Reconstruct MYC abundance by biological collection and check third-study coverage."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET


def paired_log2(egf, vehicle):
    """The paper medians each arm separately. Also show within-collection contrasts."""
    if not egf or egf.keys() != vehicle.keys():
        raise ValueError('Missing or mismatched biological replicate')
    if not all(isfinite(value) for value in (*egf.values(), *vehicle.values())):
        raise ValueError('Nonfinite abundance')
    return {
        'paired_fold': {r: 2 ** (egf[r] - vehicle[r]) for r in sorted(egf)},
        'fold_from_arm_medians': 2 ** (median(egf.values()) - median(vehicle.values())),
        'lowest_EGF_over_highest_vehicle': 2 ** (min(egf.values()) - max(vehicle.values())),
    }


def inspect_identifications(path, myc_sequence):
    # Finding a DB entry and matching a peptide are independent checks. I and L are isobaric.
    with gzip.open(path, 'rb') as stream:
        root = ET.parse(stream)
    accessions = {p.attrib['accession'] for p in root.findall('.//{*}DBSequence')}
    peptides = {p.text for p in root.findall('.//{*}PeptideSequence')}
    target = myc_sequence.replace('I', 'L')
    return {
        'database_entries': len(accessions),
        'distinct_peptide_sequences': len(peptides),
        'spectra_identified': len(root.findall('.//{*}SpectrumIdentificationResult')),
        'MYC_accessions': sorted(a for a in accessions if 'P01106' in a or 'MYC_HUMAN' in a),
        'MYC_matching_peptides': sorted(p for p in peptides if p.replace('I', 'L') in target),
    }


def gross_rppa(folder):
    import pandas as pd
    matrix = pd.read_excel(folder / 'gross_7.xlsx', sheet_name='MDD_RPPA_Level3').set_index('antibody')
    annotations = pd.read_excel(folder / 'gross_25.xlsx', sheet_name='MDD_sample_annotations',
                                keep_default_na=False).set_index('specimenID')
    annotations = annotations.loc[matrix.columns]
    cohorts = {}
    samples = {}
    hours = (1, 4, 8, 24, 48)
    for hour in hours:
        arms = {}
        for ligand, dose in (('PBS', 0), ('EGF', 10)):
            group = annotations[(annotations['experimentalTimePoint'] == hour) &
                                (annotations['ligand'] == ligand) &
                                (annotations['collection'] == 'C1')]
            if sorted(group['replicate']) != list('ABC') or not (
                    group['RPPA_QCpass'].eq(True) & group['ligandDose'].eq(dose) &
                    group['secondLigandDose'].eq(0) & group['studySite'].eq('OHSU')).all():
                raise ValueError('Unexpected Gross sample mapping or QC')
            arms[ligand] = {}
            for sid, row in group.iterrows():
                value = float(matrix.at['c-Myc', sid])
                arms[ligand][row['replicate']] = value
                samples[sid] = dict(replicate=row['replicate'], hour=hour, arm=ligand,
                                    MDACC_name=row['MDACC_name'], log2_signal=value)
        cohorts[hour] = arms
    contrasts = {h: paired_log2(a['EGF'], a['PBS']) for h, a in cohorts.items()}
    temporal = {h: {ligand: {rep: 2 ** (arms[ligand][rep] - cohorts[1][ligand][rep])
                             for rep in 'ABC'} for ligand in arms}
                for h, arms in cohorts.items() if h in (24, 48)}
    return dict(hours=contrasts, arm_fold_from_own_1h=temporal, samples=samples), matrix, annotations


def cross_study_array(folder, matrix, annotations):
    import numpy as np
    import pandas as pd
    mclean = pd.read_csv(folder / 'mmc3.csv').set_index('Sample_description')
    myc = mclean['c-Myc-R-C']
    early = {suffix or 'ligand_alone':
             paired_log2({r: log2(myc[f'{r}_1_EGF{suffix}']) for r in (1, 2, 3)},
                         {r: log2(myc[f'{r}_1_Null{suffix}']) for r in (1, 2, 3)})
             for suffix in ('', 'Tram')}
    # The A-prefixed rows mimic Gross collection labels. Compare their whole-array profiles.
    # Use documented antibody mappings and median-center each antibody within each study.
    antibody_map = pd.read_csv(folder / 'annotation.csv')
    shared = antibody_map[antibody_map.MDD.isin(mclean.columns) &
                          antibody_map.MDD_style.isin(matrix.index)]
    if not shared.MDD.is_unique or not shared.MDD_style.is_unique:
        raise ValueError('Ambiguous common antibody')
    matches = {}
    for name in mclean.index[mclean.index.str.startswith('A_')]:
        _, batch, hour, ligand, *null_number = name.split('_')
        if null_number and null_number != ['1']:
            continue   # Gross only releases one untreated baseline per biological collection.
        ligand = {'IFN': 'IFNG', 'BMP': 'BMP2', 'Null': 'ctrl'}.get(ligand, ligand)
        candidate = annotations[(annotations.replicate == {'2': 'A', '3': 'B'}[batch]) &
                                (annotations.experimentalTimePoint == int(hour)) &
                                (annotations.ligand == ligand)]
        if len(candidate) != 1:
            raise ValueError(f'Ambiguous historical array label {name}')
        matches[name] = candidate.index[0]
    gross = matrix.loc[shared.MDD_style, list(matches.values())].T
    current = np.log2(mclean.loc[list(matches), shared.MDD])
    correlation = np.corrcoef(current - current.median(), gross - gross.median())
    pairs = {}
    for i, (name, sid) in enumerate(matches.items()):
        values = correlation[i, len(matches):]
        nearest = gross.index[values.argmax()]
        pairs[name] = dict(condition_label_match=sid, nearest_profile=nearest,
                           matched_pearson=float(values[i]), nearest_pearson=float(values.max()))
    return dict(early_1h=early, total_samples=len(mclean), unprefixed_count=int(
        (~mclean.index.str.startswith('A_')).sum()), historical_rows=list(
        mclean.index[mclean.index.str.startswith('A_')]), shared_antibodies=len(shared),
                historical_comparison=pairs)


def archive_overlap(folder):
    projects = ('PRJNA639202', 'PRJNA1189550')
    with (folder / (projects[0] + '.tsv')).open() as a, (folder / (projects[1] + '.tsv')).open() as b:
        cohorts = [list(csv.DictReader(stream, delimiter='\t')) for stream in (a, b)]
    overlap = {}
    for field in ('sample_accession', 'run_accession', 'experiment_accession', 'fastq_md5'):
        groups = [{v for row in rows for v in row[field].split(';') if v} for rows in cohorts]
        if any(not row[field] for rows in cohorts for row in rows):
            raise ValueError('Incomplete ENA fields in frozen run manifest')
        overlap[field] = {'unique_counts': [len(g) for g in groups], 'intersection': sorted(set.intersection(*groups))}
    return dict(project_order=projects, archive_field_overlap=overlap)


def image_folds(rows, batch_key, arm_key, measure, batches):
    """Technical wells share a collection. Summarize them before taking an EGF/PBS ratio."""
    metrics = {}
    for batch in batches:
        arms = {arm: [float(r[measure]) for r in rows if r[batch_key] == batch and r[arm_key] == arm]
                for arm in ('EGF', 'PBS')}
        egf, pbs = (median(arms[name]) for name in ('EGF', 'PBS'))
        metrics[str(batch)] = dict(EGF_median=egf, PBS_median=pbs, EGF_wells=len(arms['EGF']),
                                   PBS_wells=len(arms['PBS']), fold=egf / pbs)
    return metrics


def image_context(folder):
    import pandas as pd
    gross = pd.read_excel(folder / 'gross_image_demo.xlsx')
    gross_rows = gross[(gross.collection == 'C1') & (gross.experimentalTimePoint == 24)].to_dict('records')
    mclean = pd.read_csv(folder / 'mclean_image_metrics.csv')
    mclean_rows = mclean[mclean.hours == 24].to_dict('records')
    report_path = Path(__file__).resolve().parents[1] / 'results' / 'myc_mclean_tmt_24h.json'
    tmt_fraction_ratio = json.loads(report_path.read_text())['ratio']['egf_over_pbs_24hr']
    return {
        'Gross': {name: image_folds(gross_rows, 'replicate', 'ligand', name, 'ABC')
                  for name in ('Well_Cell_Count', 'G2m_Proportion')},
        'McLean': {name: image_folds(mclean_rows, 'Replicate', 'Treatment', name, (1, 2, 3))
                   for name in ('Replicate_Cell_Count', 'Cytoplasmic_Size')},
        'protein_per_cell_fold_for_equal_MYC_per_cell_if_TMT_is_mass_fraction': 1 / tmt_fraction_ratio,
        'TMT_EGF_over_PBS': tmt_fraction_ratio, 'TMT_receipt_sha256': sha256(report_path.read_bytes()).hexdigest(),
    }


def audit(folder):
    gross, matrix, annotations = gross_rppa(folder)
    mclean = cross_study_array(folder, matrix, annotations)
    fasta = (folder / 'myc.fasta').read_text().splitlines()
    if '|P01106|MYC_HUMAN' not in fasta[0]:
        raise ValueError('Expected UniProt MYC reference')
    plexes = [f'20210428_Toker_{letter}_sup.mzid.gz' for letter in 'ABCD']
    hillis = {p: inspect_identifications(folder / p, ''.join(fasta[1:])) for p in plexes}
    names = ['gross_7.xlsx', 'gross_25.xlsx', 'annotation.csv', 'mmc3.csv',
             'PRJNA639202.tsv', 'PRJNA1189550.tsv', 'myc.fasta',
             'gross_image_demo.xlsx', 'mclean_image_metrics.csv', *plexes]
    return {'gross_RPPA': gross, 'mclean_RPPA': mclean, 'RNA_archive': archive_overlap(folder),
            'hillis_crude_proteome': hillis, 'separate_imaging_plates_24h': image_context(folder), 'sha256': {
                name: sha256((folder / name).read_bytes()).hexdigest() for name in names}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_folder', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(audit(args.source_folder), indent=2, allow_nan=False) + '\n')
