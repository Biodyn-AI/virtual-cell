#!/usr/bin/env python3
"""Exact PTEN reference-RNA/protein compatibility from retained sources only."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import re
from pathlib import Path

# Nuclear standard genetic code (table1), in conventional T,C,A,G codon order.
AMINO_ACIDS = 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
GENETIC_CODE = dict(zip((''.join(codon) for codon in product('TCAG', repeat=3)), AMINO_ACIDS))
PINS = {'results/pten_isoforms.json': '808d1db8377b1683b386f2e85c1779829d6ab4baa7f98cf5afa418d42251e187',
        'results/pten_transcription_feasibility.json': '4f460ac92a44999bec6916eca1fe98f7e7944f9489220c85283a31070b98cbaf'}
LONG_REFERENCES = ('NP_001291646.4', 'P60484-2')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dna_alphabet(sequence):
    sequence = sequence.upper().replace('U', 'T')
    if not sequence or set(sequence)-set('ACGT'):
        raise ValueError('Unambiguous sense-strand reference sequence required')
    return sequence


def translate(sequence):
    sequence = dna_alphabet(sequence)
    if len(sequence)%3:
        raise ValueError('Translation requires complete codons')
    return ''.join(GENETIC_CODE[sequence[index:index+3]] for index in range(0, len(sequence), 3))


def canonical_matches(sequence, protein):
    """Return every literal table1 match in the three mature sense-RNA frames."""
    sequence = dna_alphabet(sequence)
    matches = []
    for frame in range(3):
        length = 3*((len(sequence)-frame)//3)
        if length <= 0:
            continue
        peptide = translate(sequence[frame:frame+length])
        after = 0
        while (offset := peptide.find(protein, after)) >= 0:
            start = frame+3*offset
            stop = sequence[start+3*len(protein):start+3*len(protein)+3]
            matches.append({'start_nt_1based': start+1, 'last_coding_nt_1based': start+3*len(protein),
                'frame_offset_0based': frame, 'start_codon': sequence[start:start+3].replace('T','U'),
                'following_stop_codon': stop.replace('T','U') if len(stop)==3 else None,
                'followed_by_stop': len(stop)==3 and GENETIC_CODE[stop]=='*'})
            after = offset+1
    return matches


def compare_window(sequence, start_nt, protein, convention):
    sequence = dna_alphabet(sequence)
    if type(start_nt) is not int or start_nt < 1 or start_nt-1+3*len(protein) > len(sequence):
        raise ValueError('Complete protein-coding window required')
    start, end = start_nt-1, start_nt-1+3*len(protein)
    coding, stop = sequence[start:end], sequence[end:end+3]
    translated = translate(coding)
    if convention == 'CUG_initiator_Met_override':
        if coding[:3] != 'CTG':
            raise ValueError('This explicit initiation hypothesis applies only to CUG')
        translated = 'M'+translated[1:]
    elif convention != 'table1_no_initiation_override':
        raise ValueError('Declare a supported initiation convention')
    mismatches = [{'protein_position_1based': index+1, 'RNA_codon_start_nt_1based': start+3*index+1,
                   'RNA_codon': coding[3*index:3*index+3].replace('T','U'),
                   'translated_residue': observed, 'reference_residue': reference}
                  for index, (observed, reference) in enumerate(zip(translated, protein)) if observed != reference]
    return {'start_nt_1based': start_nt, 'last_coding_nt_1based': end,
            'start_codon': coding[:3].replace('T','U'), 'initiation_convention': convention,
            'translated_length': len(translated), 'translated_sequence_sha256': hashlib.sha256(translated.encode()).hexdigest(),
            'following_stop_codon': stop.replace('T','U') if len(stop)==3 else None,
            'followed_by_stop': len(stop)==3 and GENETIC_CODE[stop]=='*',
            'mismatches': mismatches, 'exact_reference_match': not mismatches,
            'initiation_or_expression_experimentally_inferred': False}



def parse_genbank(text):
    """Read the single simple versioned CDS in the one authorized counterpart."""
    version = re.search(r'^VERSION\s+(\S+)', text, re.M)
    length = re.search(r'^LOCUS\s+\S+\s+(\d+) bp', text, re.M)
    cds = re.findall(r'^     CDS\s+(\d+)\.\.(\d+)\s*$', text, re.M)
    protein = re.findall(r'/protein_id="([^"]+)"', text)
    annotated = re.findall(r'/translation="([^"]+)"', text, re.S)
    if (version is None or length is None or len(cds) != 1 or len(protein) != 1
            or len(annotated) != 1 or text.count('ORIGIN') != 1):
        raise ValueError('One complete simple versioned transcript/CDS required')
    sequence = dna_alphabet(re.sub(r'[\s0-9]', '', text.split('ORIGIN')[1].split('//')[0]))
    start, end = map(int, cds[0])
    if len(sequence) != int(length.group(1)) or not 1 <= start <= end <= len(sequence):
        raise ValueError('GenBank origin length/CDS coordinates disagree')
    return {'accession': version.group(1), 'sequence': sequence, 'protein_id': protein[0],
            'CDS_start_nt_1based': start, 'CDS_end_nt_1based': end,
            'annotated_translation': ''.join(annotated[0].split()),
            'transl_except_annotations': re.findall(r'/transl_except=([^\n]+)', text)}


def sequence_difference_region(left, right):
    """Linear common-prefix/suffix comparison, not an alignment or splice map."""
    prefix, suffix = 0, 0
    while prefix < min(len(left), len(right)) and left[prefix] == right[prefix]:
        prefix += 1
    while suffix < min(len(left), len(right))-prefix and left[-suffix-1] == right[-suffix-1]:
        suffix += 1
    return {'common_prefix_bases': prefix, 'common_suffix_bases': suffix,
            'left_changed_region': left[prefix:len(left)-suffix],
            'right_changed_region': right[prefix:len(right)-suffix]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve previous evidence')
    snapshots = {}
    for path, expected in PINS.items():
        if digest(path) != expected:
            raise ValueError('An immutable reference report changed')
        snapshots[path] = expected
    proteins, rnas = [json.loads(Path(path).read_text()) for path in PINS]
    for name, receipt in proteins['source_receipts'].items():
        path = Path('artifacts/pten_isoforms_v2')/name
        if digest(path) != receipt['sha256']:
            raise ValueError('Retained protein source changed')
        snapshots[str(path)] = receipt['sha256']
    for name, receipt in rnas['official_reference_receipts'].items():
        path = Path('artifacts/pten_transcription_v1')/name
        if digest(path) != receipt['sha256']:
            raise ValueError('Retained RNA/span source changed')
        snapshots[str(path)] = receipt['sha256']
    mature_path = Path('artifacts/pten_transcription_v1/mature_refseq.fasta')
    lines = mature_path.read_text().splitlines()
    if sum(line.startswith('>') for line in lines) != 1 or lines[0].split()[0] != '>NM_000314.8':
        raise ValueError('One exact retained mature transcript required')
    mature = dna_alphabet(''.join(lines[1:]))
    if hashlib.sha256(mature.replace('T','U').encode()).hexdigest() != rnas['references']['mature_refseq.fasta']['rna_U_sha256']:
        raise ValueError('Parsed mature RNA differs from the frozen ledger')
    records = proteins['official_protein_records']
    for accession in ('NP_000305.3', *LONG_REFERENCES):
        if hashlib.sha256(records[accession]['sequence'].encode()).hexdigest() != records[accession]['sequence_sha256']:
            raise ValueError('Retained protein literal/digest disagreement')
    canonical = records['NP_000305.3']['sequence']
    matches = canonical_matches(mature, canonical)
    long_checks = {}
    for accession in LONG_REFERENCES:
        reference = records[accession]['sequence']
        if not reference.endswith(canonical):
            raise ValueError('Long reference is outside the audited intact-canonical-suffix family')
        extension = len(reference)-len(canonical)
        candidates = []
        for match in matches:
            start = match['start_nt_1based']-3*extension
            if start <= 0:
                continue
            literal = compare_window(mature, start, reference, 'table1_no_initiation_override')
            initiated = (compare_window(mature, start, reference, 'CUG_initiator_Met_override')
                         if literal['start_codon']=='CUG' else None)
            candidates.append({'canonical_suffix_start_nt_1based': match['start_nt_1based'],
                'extension_residues': extension, 'literal_table1': literal, 'CUG_Met_initiation_hypothesis': initiated})
        long_checks[accession] = {'reference_sequence_sha256': records[accession]['sequence_sha256'],
            'length': len(reference), 'exact_literal_matches_any_frame': canonical_matches(mature, reference),
            'canonical_suffix_aligned_candidates': candidates}
    # The genomic span is authenticated above, never translated or aligned here.
    entry = json.loads(Path('artifacts/pten_isoforms_v2/uniprot_entry.json').read_text())
    retained_start_notes = []
    def find_notes(item):
        if isinstance(item, dict):
            for value in item.values(): find_notes(value)
        elif isinstance(item, list):
            for value in item: find_notes(value)
        elif isinstance(item, str) and re.search(r'\b(?:CUG|CTG)\b', item):
            retained_start_notes.append(item)
    find_notes(entry)
    counterpart_path = Path('artifacts/pten_compatibility_counterpart_v1/NM_001304717.5.gb')
    counterpart_sha = 'd79a20bfe4a0da80dd823e608da26cd868b944fe5c665d5d37da3955999a7247'
    if digest(counterpart_path) != counterpart_sha:
        raise ValueError('The single authorized GenBank counterpart changed')
    snapshots[str(counterpart_path)] = counterpart_sha
    receipt_path = counterpart_path.with_name('receipt.json')
    snapshots[str(receipt_path)] = digest(receipt_path)
    acquisition = json.loads(receipt_path.read_text())
    if acquisition['sha256'] != counterpart_sha or acquisition['bytes'] > 256*1024:
        raise ValueError('Counterpart acquisition receipt mismatch')
    counterpart = parse_genbank(counterpart_path.read_text())
    if counterpart['accession'] != 'NM_001304717.5' or counterpart['protein_id'] != 'NP_001291646.4':
        raise ValueError('Counterpart transcript/protein linkage disagrees with retained evidence')
    coding = counterpart['sequence'][counterpart['CDS_start_nt_1based']-1:counterpart['CDS_end_nt_1based']]
    if (translate(coding[-3:]) != '*' or translate(coding[:-3]) != records['NP_001291646.4']['sequence']
            or counterpart['annotated_translation'] != records['NP_001291646.4']['sequence']):
        raise ValueError('Counterpart annotated CDS does not exactly encode its Long reference')
    counterpart_counts = Counter(counterpart['sequence'].replace('T', 'U'))
    counterpart_checks = {accession: {
        'literal_table1': compare_window(counterpart['sequence'], counterpart['CDS_start_nt_1based'],
                                        records[accession]['sequence'], 'table1_no_initiation_override'),
        'CUG_Met_initiation_hypothesis': compare_window(counterpart['sequence'], counterpart['CDS_start_nt_1based'],
                                        records[accession]['sequence'], 'CUG_initiator_Met_override')}
        for accession in LONG_REFERENCES}
    # Search the retained Long N-terminal prefix separately: a partial CUG match
    # must never be reported as encoding the complete Long protein.
    prefix_candidates = canonical_matches(mature, records['NP_001291646.4']['sequence'][:21])
    prefix_diagnostics = []
    for found in prefix_candidates:
        start = found['start_nt_1based']
        peptide = translate(mature[start-1:start-1+576*3])
        reference = records['NP_001291646.4']['sequence']
        first_mismatch = next((i+1 for i, pair in enumerate(zip(peptide, reference)) if pair[0]!=pair[1]), None)
        prefix_diagnostics.append({'CUG_start_nt_1based': start, 'start_codon': found['start_codon'],
            'matching_N_terminal_residues': first_mismatch-1 if first_mismatch else len(reference),
            'first_mismatch_position_1based': first_mismatch,
            'first_internal_stop_position_1based': peptide.index('*')+1 if '*' in peptide else None,
            'complete_Long_reference_match': peptide == reference})
    snapshots[str(Path(__file__).resolve())] = digest(__file__)
    if any(digest(path) != sha for path, sha in snapshots.items()):
        raise ValueError('Retained sources or audit script changed')
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'input_sha256': snapshots,
        'mature_reference': {'accession': 'NM_000314.8', 'MANE_alias': 'ENST00000371953.8',
            'length': len(mature), 'RNA_U_sha256': rnas['references']['mature_refseq.fasta']['rna_U_sha256']},
        'method': 'Exhaustive three-frame literal nuclear-table1 search on mature sense RNA; Long windows aligned by exact retained canonical403 suffix. CUG initiatorMet is an explicit separate convention, not a nucleotide edit.',
        'canonical403_matches': matches, 'Long576_reference_checks': long_checks,
        'retained_UniProt_CUG_CTG_metadata': retained_start_notes,
        'current_mature_RNA_Long_prefix_diagnostics': prefix_diagnostics,
        'authorized_counterpart': {'accession': counterpart['accession'], 'protein_id': counterpart['protein_id'],
            'length': len(counterpart['sequence']), 'RNA_U_sha256': hashlib.sha256(counterpart['sequence'].replace('T','U').encode()).hexdigest(),
            'base_counts': {base: counterpart_counts[base] for base in 'ACGU'},
            'CDS_start_nt_1based': counterpart['CDS_start_nt_1based'], 'CDS_end_nt_1based': counterpart['CDS_end_nt_1based'],
            'transl_except_annotations': counterpart['transl_except_annotations'],
            'GenBank_annotated_translation_equals_retained_RefSeq_Long': True,
            'canonical403_matches': canonical_matches(counterpart['sequence'], canonical),
            'Long576_reference_checks': counterpart_checks,
            'literal_RNA_difference_from_current_MANE': sequence_difference_region(mature, counterpart['sequence']),
            'acquisition_receipt': acquisition,
            'included_in_existing_frozen_RNA_cost_simplex': False,
            'qualification': 'New versioned reference vector; no silent replacement or automatic extension of an earlier resource certificate.'},
        'genomic_span': {'reference': 'NC_000010.11:87863625-87971930:+', 'length': 108306,
            'RNA_U_sha256': rnas['references']['genomic_span_refseq.fasta']['rna_U_sha256'],
            'declared_spliced_transcript': 'MANE NM_000314.8/ENST00000371953.8',
            'annotated_splicing_required': True, 'exon_map_reconstructed': False,
            'continuous_genomic_translation_performed': False, 'interpretation': 'Intron-inclusive reference-cost hypothesis; not mature coding sequence.'},
        'source_isoform_or_expression_inferred': False, 'RNA_editing_or_allelic_variant_inferred': False,
        'frozen_protocols_native_models_and_accepted_outputs_modified': False,
        'cost_superset_qualification': 'The independent RNA-cost and protein-cost simplexes certify a conservative Cartesian superset. Restricting to compatible RNA/protein pairs cannot invalidate a feasibility certificate covering that superset; incompatible pairs remain cost sensitivity, not actual encoded/expressed isoforms.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        handle.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'canonical': matches,
        'current_MANE_Long_prefix_diagnostics': prefix_diagnostics,
        'matched_Long_counterpart': counterpart['accession'],
        'counterpart_Long_mismatch_positions': {key: {mode: [item['protein_position_1based'] for item in comparison['mismatches']] for mode, comparison in values.items()} for key, values in counterpart_checks.items()}}, indent=2))


if __name__ == '__main__':
    main()
