#!/usr/bin/env python3
"""PTEN reference RNA incorporation feasibility; no accepted coupling changes."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

import libsbml
import numpy as np

NATIVE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
PINS = {'results/mane_sequence_audit.json': 'd26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
        'results/expression_sequence_audit.json': 'f90e8ae31f029c4aae2015d5a5b7e147b41a9005934fbfd81d98ea3ad67b9f9f',
        'artifacts/metabolism/human2.xml': 'dc0efd8009a8b680bde7040440f2e3592027dd118833445092ebd8d7bc425ddf'}
BASES = {'A': 'ATP', 'C': 'CTP', 'G': 'GTP', 'U': 'UTP'}
ASSETS = {
    'mature_refseq.fasta': ('NM_000314.8', 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NM_000314.8&rettype=fasta&retmode=text'),
    'genomic_span_refseq.fasta': ('NC_000010.11:87863625-87971930', 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000010.11&seq_start=87863625&seq_stop=87971930&strand=1&rettype=fasta&retmode=text'),
}


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def reference_fasta(text, identifier):
    lines = text.splitlines()
    headers = [line[1:].strip() for line in lines if line.startswith('>')]
    if len(headers) != 1 or not lines or not lines[0].startswith('>') or headers[0].split()[0] != identifier:
        raise ValueError('One exact requested FASTA accession/region required')
    sequence = ''.join(''.join(line.split()) for line in lines[1:]).upper()
    if not sequence or set(sequence)-set('ACGT'):
        raise ValueError('A complete unambiguous DNA-alphabet reference required')
    rna = sequence.replace('T', 'U')
    counts = Counter(rna)
    return {'identifier': identifier, 'header': headers[0], 'length': len(sequence),
            'dna_alphabet_sha256': hashlib.sha256(sequence.encode()).hexdigest(),
            'rna_U_sha256': hashlib.sha256(rna.encode()).hexdigest(),
            'base_counts': {base: counts[base] for base in BASES},
            'terminal_A_run_length': len(sequence)-len(sequence.rstrip('A')),
            'polyA_tail_inferred': False, 'sequence_strings_retained_only_in_source_fasta': True}


def rna_trajectory(times, *, total, active0, on, off, volume, transcription, degradation, rna0):
    """Analytic closed source subsystem, preserving literal inverse-volume clock."""
    times = np.asarray(times, float)
    values = [total, active0, on, off, volume, transcription, degradation, rna0]
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0 or not np.all(np.isfinite(times))
            or not np.all(np.diff(times) > 0) or not np.all(np.isfinite(values))
            or min(total, active0, on, off, transcription, degradation, rna0) < 0
            or active0 > total or volume <= 0 or on+off <= 0):
        raise ValueError('Finite nonnegative source quantities and increasing zero-origin times required')
    lam = (on+off)/volume
    equilibrium = total*on/(on+off)
    delta = active0-equilibrium
    active = equilibrium+delta*np.exp(-lam*times)
    integral_active = equilibrium*times+delta*(-np.expm1(-lam*times))/lam
    cumulative = transcription*integral_active*volume*1e-9
    if degradation == 0:
        rna = rna0+transcription*integral_active
    else:
        slow = np.exp(-degradation*times)
        transient = (times*slow if degradation == lam else
                     (slow-np.exp(-lam*times))/(lam-degradation))
        rna = rna0*slow+transcription*equilibrium*(-np.expm1(-degradation*times))/degradation+transcription*delta*transient
    return {'active_nM': active, 'rna_nM': rna, 'gross_rna_birth_mol': cumulative,
            'native_switching_lambda': lam,
            'gross_rna_birth_rate_mol_s': transcription*active*volume*1e-9}


def nucleotide_demand(counts, births):
    if (set(counts) != set(BASES) or any(type(value) is not int or value < 0 for value in counts.values())
            or sum(counts.values()) == 0 or not np.isfinite(births) or births < 0):
        raise ValueError('Four nonnegative integer reference-base counts and nonnegative RNA births required')
    return {BASES[base]: count*float(births) for base, count in counts.items()}


def source_context(path):
    if digest(path) != NATIVE_SHA256:
        raise ValueError('Native source differs from the pinned baseline')
    document = libsbml.readSBMLFromString(path.read_text())
    model = document.getModel()
    laws = {'vGac102': 'k2540 * ig_PTEN', 'vGin102': 'k2681 * ag_PTEN',
            'vTC102': '(k2822_1 * ag_PTEN + k2822_2 * ag_PTEN * 0) * Cytoplasm',
            'vTCd102': 'k2963 * m_PTEN * Cytoplasm'}
    for name, expected in laws.items():
        if libsbml.formulaToL3String(model.getReaction(name).getKineticLaw().getMath()) != expected:
            raise ValueError('Reviewed RNA subsystem law changed')
    nets = {}
    for reaction in model.getListOfReactions():
        amounts = {}
        for sign, participants in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
            for item in participants:
                if item.getSpecies() in {'ag_PTEN', 'ig_PTEN', 'm_PTEN'}:
                    amounts[item.getSpecies()] = amounts.get(item.getSpecies(), 0)+sign*item.getStoichiometry()
        if amounts:
            nets[reaction.getId()] = amounts
    if nets != {'vGac102': {'ig_PTEN': -1., 'ag_PTEN': 1.},
                'vGin102': {'ag_PTEN': -1., 'ig_PTEN': 1.},
                'vTC102': {'m_PTEN': 1.}, 'vTCd102': {'m_PTEN': -1.}}:
        raise ValueError('RNA or effective promoter pool stoichiometry changed')
    if any(model.getSpecies(name).getCompartment() != 'Cytoplasm' for name in ['ag_PTEN', 'ig_PTEN', 'm_PTEN']):
        raise ValueError('The reviewed RNA subsystem must remain cytoplasmic')
    parameters = {name: model.getParameter(name).getValue() for name in ['k2540', 'k2681', 'k2822_1', 'k2822_2', 'k2963']}
    active = model.getSpecies('ag_PTEN').getInitialConcentration()
    inactive = model.getSpecies('ig_PTEN').getInitialConcentration()
    values = {'total': active+inactive, 'active0': active, 'on': parameters['k2540'], 'off': parameters['k2681'],
              'volume': model.getCompartment('Cytoplasm').getSize(), 'transcription': parameters['k2822_1'],
              'degradation': parameters['k2963'], 'rna0': model.getSpecies('m_PTEN').getInitialConcentration()}
    return {'parameters': parameters, 'laws': laws, 'stoichiometry': nets, 'analytic_inputs': values,
            'source_isoform_resolved': False, 'native_transcription_has_signaling_regulator': False,
            'effective_promoter_not_physical_DNA_count': True,
            'kinetic_parameter_units': {name: model.getParameter(name).getUnits() for name in parameters}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', type=Path, default=Path('runs/pten_coupling_v2'))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve existing audit output')
    native = Path('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml')
    source = source_context(native)
    inputs = {str(native): digest(native), str(Path(__file__).resolve()): digest(__file__)}
    for path, expected in PINS.items():
        if digest(path) != expected:
            raise ValueError('Preserved reference/source ledger changed: '+path)
        inputs[path] = expected
    mane, psim = [json.loads(Path(path).read_text()) for path in list(PINS)[:2]]
    row = next(row for row in mane['selected_summary_rows'] if row['symbol'] == 'PTEN')
    if [row[key] for key in ['RefSeq_nuc','Ensembl_nuc','GRCh38_chr','chr_start','chr_end','chr_strand']] != [
            'NM_000314.8','ENST00000371953.8','NC_000010.11','87863625','87971930','+']:
        raise ValueError('Declared MANE reference coordinates changed')
    archive = next(row for row in psim['selected_archive_rows'] if row['gene_symbols'] == ['PTEN'])
    args.source_dir.mkdir(parents=True, exist_ok=False)
    references, receipts = {}, {}
    for name, (identifier, url) in ASSETS.items():
        timestamp = datetime.now(timezone.utc).isoformat()
        with urllib.request.urlopen(url, timeout=30) as response:
            body = response.read(512*1024+1)
            headers = {key: response.headers.get(key) for key in ['Content-Type','Last-Modified','ETag']}
        if len(body) > 512*1024:
            raise ValueError('Bounded official reference asset exceeded512KiB')
        destination = args.source_dir/name
        with destination.open('xb') as handle:
            handle.write(body)
        inputs[str(destination)] = hashlib.sha256(body).hexdigest()
        references[name] = reference_fasta(body.decode(), identifier)
        receipts[name] = {'url': url, 'retrieved_utc': timestamp, 'bytes': len(body),
                          'sha256': inputs[str(destination)], 'response_headers': headers,
                          'hash_origin': 'Our bounded authoritative HTTPS acquisition receipt'}
    mature, span = references['mature_refseq.fasta'], references['genomic_span_refseq.fasta']
    if (mature['length'] != 8515 or mature['rna_U_sha256'] != archive['sequences']['MRNA_SEQ']['sha256_normalized']
            or mature['dna_alphabet_sha256'] != '94af8b92c6dabc398d64c724165cd05ec0d37aa39e2c8df991fdaae1847a02c9'
            or span['length'] != 108306):
        raise ValueError('Versioned reference RNA/span failed preserved reference facts')
    manifest_path, summary_path = args.run/'manifest.json', args.run/'summary.json'
    manifest, accepted = json.loads(manifest_path.read_text()), json.loads(summary_path.read_text())
    if (manifest['inputs_sha256']['native_sbml'] != NATIVE_SHA256
            or not accepted['passed_chemical_numerical_coupling_checks']):
        raise ValueError('Accepted matching native coupling run required')
    inputs.update({str(path): digest(path) for path in [manifest_path, summary_path]})
    checks = {}
    for condition in accepted['protocol']['conditions']:
        path = args.run/(condition['name']+'.npz')
        inputs[str(path)] = digest(path)
        with np.load(path, allow_pickle=False) as trace:
            predicted = rna_trajectory(trace['times'], **source['analytic_inputs'])
            errors = {}
            for species, key in [('ag_PTEN','active_nM'), ('m_PTEN','rna_nM')]:
                observed = trace['concentrations'][:, trace['species'].tolist().index(species)]
                errors[species] = float(np.max(abs(observed-predicted[key])/(1e-12+1e-6*abs(predicted[key]))))
            checks[condition['name']] = {'maximum_normalized_state_error': errors,
                'gross_rna_birth_mol': float(predicted['gross_rna_birth_mol'][-1]),
                'initial_gross_rna_birth_rate_mol_s': float(predicted['gross_rna_birth_rate_mol_s'][0]),
                'mature_body_NTP_mol_per_horizon': nucleotide_demand(mature['base_counts'], predicted['gross_rna_birth_mol'][-1]),
                'genomic_span_NTP_mol_per_horizon': nucleotide_demand(span['base_counts'], predicted['gross_rna_birth_mol'][-1])}
    document = libsbml.readSBMLFromFile('artifacts/metabolism/human2.xml')
    ntps = [{'sbml_id': item.getId(), 'name': item.getName(), 'compartment': item.getCompartment()}
            for item in document.getModel().getListOfSpecies()
            if item.getCompartment() == 'n' and item.getName() in set(BASES.values())]
    if {item['name'] for item in ntps} != set(BASES.values()):
        raise ValueError('Expected nuclear NTP source identities absent')
    if any(digest(path) != sha for path, sha in inputs.items()):
        raise ValueError('An input, new source snapshot or audit script changed during this read-only audit')
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'native_source': source,
              'input_sha256': inputs, 'official_reference_receipts': receipts, 'references': references,
              'archive_precursor': archive['sequences']['PREMRNA_SEQ'],
              'official_span_matches_archived_precursor': span['rna_U_sha256'] == archive['sequences']['PREMRNA_SEQ']['sha256_normalized'],
              'declared_span_to_mature_length_ratio': span['length']/mature['length'],
              'Human2_nuclear_NTP_identities_only': ntps, 'metabolic_flux_solved': False,
              'retained_trajectory_checks': checks,
              'numerical_tolerance': '1e-12nM +1e-6relative against analytic closed source subsystem',
              'passed': all(error <= 1 for check in checks.values() for error in check['maximum_normalized_state_error'].values()),
              'accepted_coupling_modified': False, 'source_and_retained_inputs_unchanged': True,
              'physical_transcription_or_processing_kinetics_inferred': False,
              'interpretation': 'Gross templated-base incorporation reference ledgers per native effective RNA birth. Mature body is a conditional retained-base lower bound, not net uptake or total energetic cost. Genomic span is a separate intron-inclusive template hypothesis, not a full nascent-RNA/termination model.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': report['passed'], 'output': str(args.output),
        'official_span_matches_archived_precursor': report['official_span_matches_archived_precursor'],
        'horizon_checks': checks}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
