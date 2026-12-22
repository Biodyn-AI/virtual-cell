#!/usr/bin/env python3
"""Pinned PTEN reference chains and explicit isoform sensitivity for coupling."""

from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import urllib.request
import xml.etree.ElementTree as ET

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
NATIVE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
EXPECTED = {
    'NP_000305.3': (403, '2675a6cc946076d70342977845afe793269c5987a998382100bede64d1e61b42'),
    'NP_001291646.4': (576, '3e5b73b85ff278d44e96c3fcebf5a2040418609061185599b678eed2c15e4101'),
    'NP_001291647.1': (206, '43a01211afd080e60d2a12c4befd81c46bd6022e92073a31ccfd7ca31186c1f9'),
    'P60484-2': (576, '6986fc0299d787e8ec4c19d865c2de16678231814b070ef8ca80fe02f59c7be9'),
    'P60484-3': (175, 'c41d70eb09e7dc79bacb5e1490300e28fe79e6793f058e95fa41fa4a007c3c54'),
}
ASSETS = {
    'uniprot_entry.json': ('https://rest.uniprot.org/uniprotkb/P60484.json', 1000000),
    'uniprot_alpha.fasta': ('https://rest.uniprot.org/uniprotkb/P60484-2.fasta', 10000),
    'uniprot_isoform3.fasta': ('https://rest.uniprot.org/uniprotkb/P60484-3.fasta', 10000),
    'refseq_proteins.fasta': ('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id=NP_000305.3,NP_001291646.4,NP_001291647.1&rettype=fasta&retmode=text', 100000),
}


def parse_fasta(text):
    records = {}
    accession, header, fragments = None, None, []
    def finish():
        if accession is not None:
            if accession in records:
                raise ValueError('Duplicate FASTA accession')
            records[accession] = {'header': header, 'sequence': ''.join(fragments)}
    for line in text.splitlines():
        if line.startswith('>'):
            finish()
            header = line[1:].strip()
            token = header.split()[0]
            accession = token.split('|')[1] if token.startswith(('sp|', 'tr|')) else token
            fragments = []
        elif line.strip():
            if accession is None:
                raise ValueError('Sequence precedes FASTA accession')
            fragments.append(''.join(line.split()).upper())
    finish()
    return records


def protein_record(identifier, sequence):
    if not sequence or any(letter not in AMINO_ACIDS for letter in sequence):
        raise ValueError('A complete unambiguous standard-amino-acid chain is required')
    counts = Counter(sequence)
    return {'reference_id': identifier, 'sequence': sequence, 'length': len(sequence),
            'sequence_sha256': hashlib.sha256(sequence.encode()).hexdigest(),
            'amino_acid_counts': {aa: counts[aa] for aa in AMINO_ACIDS},
            'chain_basis': 'Unprocessed reference translation product / amino-acid incorporation basis, including its encoded first residue; release does not establish processing or folding',
            'mature_protein_processing_applied': False}


def extension_comparison(canonical, extended):
    if len(extended) <= len(canonical) or not extended.endswith(canonical):
        raise ValueError('Extended reference must retain the entire canonical chain as a suffix')
    prefix = extended[:-len(canonical)]
    return {'extension_length': len(prefix), 'extension_sequence': prefix,
            'extension_amino_acid_counts': protein_record('extension', prefix)['amino_acid_counts'],
            'length_ratio_to_canonical': len(extended) / len(canonical)}


def residue_differences(left, right):
    if len(left) != len(right):
        raise ValueError('Residue-by-residue comparison requires equal lengths')
    return [{'position_1_based': index + 1, 'left': a, 'right': b}
            for index, (a, b) in enumerate(zip(left, right)) if a != b]


def mixture_counts(records, weights):
    if (not weights or any(name not in records for name in weights)
            or any(not math.isfinite(value) or value < 0 for value in weights.values())
            or not math.isclose(sum(weights.values()), 1, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('Explicit nonnegative reference weights must sum to one')
    return {aa: sum(weights[name] * records[name]['amino_acid_counts'][aa] for name in weights)
            for aa in AMINO_ACIDS}


def acquire(directory):
    directory.mkdir(parents=True, exist_ok=False)
    records, receipts = {}, {}
    for name, (url, limit) in ASSETS.items():
        retrieved = datetime.now(timezone.utc).isoformat()
        with urllib.request.urlopen(url, timeout=45) as response:
            body = response.read(limit + 1)
            headers = {key: response.headers.get(key) for key in ['Content-Type', 'Last-Modified', 'X-UniProt-Release', 'X-UniProt-Release-Date']}
        if len(body) > limit:
            raise ValueError('Official asset exceeds its bounded acquisition size')
        with (directory / name).open('xb') as handle:
            handle.write(body)
        records[name] = body
        receipts[name] = {'url': url, 'retrieved_at_utc': retrieved, 'bytes': len(body),
                          'sha256': hashlib.sha256(body).hexdigest(), 'headers': headers,
                          'receipt_scope': 'Our acquisition hash; protein sequences independently checked against fixed expected digests'}
    return records, receipts


def native_context(path):
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != NATIVE_SHA256:
        raise ValueError('Native model differs from the pinned baseline')
    model = ET.fromstring(body).find('{*}model')
    species = {entry.get('id'): entry for entry in model.findall('{*}listOfSpecies/{*}species')}
    parameters = {entry.get('id'): entry for entry in model.findall('{*}listOfParameters/{*}parameter')}
    reaction = next(entry for entry in model.findall('{*}listOfReactions/{*}reaction') if entry.get('id') == 'vTL102')
    if [(entry.get('species'), entry.get('stoichiometry')) for entry in reaction.findall('{*}listOfProducts/{*}speciesReference')] != [('PTEN', '1')]:
        raise ValueError('Unexpected native PTEN translation product')
    if reaction.findall('{*}listOfReactants/{*}speciesReference') or {entry.get('species') for entry in reaction.findall('{*}listOfModifiers/{*}modifierSpeciesReference')} != {'m_PTEN', 'EIF4E'}:
        raise ValueError('Unexpected native PTEN translation participants')
    if any(species[name].get('compartment') != 'Cytoplasm' for name in ['PTEN', 'm_PTEN', 'PIP3_PTEN']):
        raise ValueError('PTEN quantity basis is not the audited cytoplasmic context')
    compartment = next(entry for entry in model.findall('{*}listOfCompartments/{*}compartment') if entry.get('id') == 'Cytoplasm')
    return {'native_model_sha256': NATIVE_SHA256, 'translation_reaction': 'vTL102',
            'product': 'PTEN', 'modifiers': ['m_PTEN', 'EIF4E'], 'compartment': 'Cytoplasm',
            'compartment_litre': float(compartment.get('size')),
            'law': 'k104_1*m_PTEN*(EIF4E/(k104_2+EIF4E))*Cytoplasm',
            'mathml': ET.tostring(reaction.find('{*}kineticLaw/{*}math'), encoding='unicode'),
            'parameters': {name: float(parameters[name].get('value')) for name in ['k104_1', 'k104_2']},
            'initial_concentrations_nM': {name: float(species[name].get('initialConcentration')) for name in ['PTEN', 'm_PTEN', 'PIP3_PTEN']},
            'source_isoform_identifier': None, 'source_isoform_resolved': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path('artifacts/pten_isoforms_v1'))
    parser.add_argument('--output', type=Path, default=Path('results/pten_isoforms.json'))
    parser.add_argument('--native', type=Path, default=Path('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'))
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError('Choose a fresh result path; earlier evidence is never replaced')
    if shutil.disk_usage(args.native.parent).free < 1_100_000_000:
        raise ValueError('Preserve at least one GB free disk plus a bounded artifact buffer')
    context = native_context(args.native)
    mane_path, psim_path = Path('results/mane_sequence_audit.json'), Path('results/expression_sequence_audit.json')
    mane, psim = json.loads(mane_path.read_text()), json.loads(psim_path.read_text())
    assets, receipts = acquire(args.source_dir)
    entry = json.loads(assets['uniprot_entry.json'])
    if entry['primaryAccession'] != 'P60484' or entry['entryAudit']['entryVersion'] != 227 or entry['entryAudit']['sequenceVersion'] != 1:
        raise ValueError('UniProt metadata differs from the explicitly audited entry version227/SV1')
    fasta = {}
    for name, expected_ids in [('refseq_proteins.fasta', {'NP_000305.3', 'NP_001291646.4', 'NP_001291647.1'}),
                               ('uniprot_alpha.fasta', {'P60484-2'}), ('uniprot_isoform3.fasta', {'P60484-3'})]:
        parsed = parse_fasta(assets[name].decode())
        if set(parsed) != expected_ids:
            raise ValueError('Official asset has unexpected accession records: ' + name)
        fasta.update(parsed)
    if set(fasta) != set(EXPECTED):
        raise ValueError('Official FASTA accession set differs from the audited references')
    proteins = {}
    for accession, (length, checksum) in EXPECTED.items():
        record = protein_record(accession, fasta[accession]['sequence'])
        if record['length'] != length or record['sequence_sha256'] != checksum:
            raise ValueError('Official versioned protein sequence differs from its pinned digest: ' + accession)
        proteins[accession] = {**record, 'source_fasta_header': fasta[accession]['header']}
    canonical = proteins['NP_000305.3']
    if entry['sequence']['value'] != canonical['sequence']:
        raise ValueError('UniProt canonical sequence differs from RefSeq')
    alpha_feature = next(feature for feature in entry['features'] if feature.get('featureId') == 'VSP_055420')
    if alpha_feature['alternativeSequence']['alternativeSequences'][0] + canonical['sequence'][1:] != proteins['P60484-2']['sequence']:
        raise ValueError('UniProt alpha FASTA differs from entry-version227 alternative-sequence annotation')
    if proteins['NP_001291647.1']['sequence'] != canonical['sequence'][197:]:
        raise ValueError('RefSeq isoform3 is not the audited canonical198–403 suffix')
    mane_record = next(record for record in mane['selected_fasta_records']['refseq_protein.faa.gz'] if record['accession'] == 'NP_000305.3')
    psim_record = next(record for record in psim['selected_archive_rows'] if record['source_record_index'] == 800)
    for summary in [mane_record['composition'], psim_record['sequences']['PROTEIN_SEQ']]:
        if summary['sha256_normalized'] != canonical['sequence_sha256'] or summary['standard_amino_acid_counts'] != canonical['amino_acid_counts']:
            raise ValueError('Existing MANE/PSIM reference facts disagree with the acquired canonical sequence')
    variants = {name: extension_comparison(canonical['sequence'], proteins[name]['sequence'])
                for name in ['NP_001291646.4', 'P60484-2']}
    differences = residue_differences(proteins['NP_001291646.4']['sequence'], proteins['P60484-2']['sequence'])
    if differences != [{'position_1_based': 1, 'left': 'L', 'right': 'M'},
                       {'position_1_based': 65, 'left': 'S', 'right': 'C'}]:
        raise ValueError('Long references differ from the two audited residue disagreements')
    alternatives = {name: proteins[name] for name in ['NP_000305.3', 'NP_001291646.4', 'P60484-2']}
    envelope = {aa: {'minimum': min(row['amino_acid_counts'][aa] for row in alternatives.values()),
                     'maximum': max(row['amino_acid_counts'][aa] for row in alternatives.values())} for aa in AMINO_ACIDS}
    unchanged = hashlib.sha256(args.native.read_bytes()).hexdigest() == NATIVE_SHA256
    report = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'runnable_explicit_reference_isoform_hypothesis_not_source_isoform_resolution',
              'native_context': context, 'canonical_reference': {**canonical, 'aliases': ['P60484-1', 'ENSP00000361021.3'], 'transcript_references': ['NM_000314.8', 'ENST00000371953.8']},
              'official_protein_records': proteins, 'uniprot_entry_audit': entry['entryAudit'],
              'uniprot_initiator_and_chain_annotations': [f for f in entry['features'] if f['type'] in ['Initiator methionine', 'Chain']],
              'source_receipts': receipts,
              'existing_ledger_receipts': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [mane_path, psim_path]},
              'reference_agreement': {'canonical_RefSeq_UniProt_MANE_PSIM_equal': True, 'source_cell_isoform_inferred': False},
              'long_extensions': variants, 'long_reference_residue_disagreements': differences,
              'sensitivity': {'scope': 'Cost-only reference alternatives with intact canonical-chain suffix; not a complete biological isoform census or an inferred cell mixture',
                             'admissible_cost_reference_ids': list(alternatives), 'residue_count_range': [403, 576],
                             'maximum_total_residue_ratio': 576 / 403, 'per_amino_acid_envelope': envelope,
                             'ten_percent_long_refseq_example_counts': mixture_counts(alternatives, {'NP_000305.3': 0.9, 'NP_001291646.4': 0.1}),
                             'weights_are_measured': False},
              'excluded_non_equivalent_references': {'NP_001291647.1': '206-aa C-terminal suffix, lacking the canonical catalytic Cys124 region; not interchangeable with the native PTEN enzyme',
                                                    'P60484-3': '175-aa alternative splice product; same isoform3 label does not establish equivalence to RefSeq isoform3'},
              'coupling_contract': {'id': 'pten_canonical_released_chain_reference_v1', 'assumption': 'Explicit canonical-reference hypothesis, supported by reference concordance and MCF10A canonical-sized bands; source isoform remains unresolved',
                                    'native_production_reaction': 'vTL102', 'native_product': 'PTEN', 'reference_accession': 'NP_000305.3',
                                    'reference_sequence_sha256': canonical['sequence_sha256'], 'amino_acid_incorporations_per_completed_translation': 403,
                                    'amino_acid_demand_per_released_chain': canonical['amino_acid_counts'],
                                    'demand_basis': 'Gross reference-ORF amino-acid incorporations per completed model translation, before any processing/recycling credit; not physical mature-chain composition',
                                    'quantity_interface': 'Actual cytoplasmic translation extent rate and explicit amount conversion; no molecule-count or resource-flux inference from concentration alone',
                                    'forbidden_inferences': ['Source isoform experimentally established', 'Released chain automatically folded/mature/functional', 'PTEN-L secretion or mitochondrial targeting modeled', 'Isoform mixture weights measured', 'Energy/tRNA or nucleotide costs derived from amino-acid sequence alone']},
              'limitations': ['No source peptide-level or N-terminal proteoform assignment found', 'Other reported non-AUG PTEN proteoforms may lie outside this official-reference subset', 'No native/catalog equations, parameters, annotations or initial concentrations modified'],
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'native_file_unchanged': unchanged,
              'retained_source_bytes': sum(path.stat().st_size for path in args.source_dir.iterdir() if path.is_file())}
    if not unchanged or report['retained_source_bytes'] > 10_000_000:
        raise ValueError('Native preservation or retained-source budget failed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (args.source_dir / 'source_receipts.json').open('x') as handle:
        handle.write(json.dumps(receipts, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'canonical_length': canonical['length'],
                      'canonical_counts': canonical['amino_acid_counts'], 'long_lengths': {name: proteins[name]['length'] for name in variants},
                      'maximum_total_residue_ratio': 576 / 403, 'retained_source_bytes': report['retained_source_bytes'],
                      'source_isoform_resolved': False, 'native_file_unchanged': unchanged}, indent=2))


if __name__ == '__main__':
    main()
