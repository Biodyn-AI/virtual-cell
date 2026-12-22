"""Exact ordinary CDS validation against retained, same-row MANE references.

This is a reference gate. It assigns no reference isoform to a source cell and
does not repair unsupported annotations or choose alternative accessions.
"""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import re

AA = 'ACDEFGHIKLMNPQRSTVWY'
REFERENCE_PAIRS = (
    ('CFLAR', 'NM_003879.7', 'NP_003870.4'), ('BFAR', 'NM_016561.3', 'NP_057645.1'),
    ('CASP6', 'NM_001226.4', 'NP_001217.2'), ('XIAP', 'NM_001167.4', 'NP_001158.2'),
    ('PARP1', 'NM_001618.4', 'NP_001609.2'), ('BID', 'NM_001196.4', 'NP_001187.1'),
    ('BAX', 'NM_138761.4', 'NP_620116.1'), ('APAF1', 'NM_181861.2', 'NP_863651.1'),
    ('BAD', 'NM_032989.3', 'NP_116784.1'), ('BBC3', 'NM_014417.5', 'NP_055232.1'),
    ('PMAIP1', 'NM_021127.3', 'NP_066950.1'), ('BCL2L11', 'NM_138621.5', 'NP_619527.1'),
    ('EGFR', 'NM_005228.5', 'NP_005219.2'), ('ERBB2', 'NM_004448.4', 'NP_004439.2'),
    ('ERBB3', 'NM_001982.4', 'NP_001973.2'), ('ERBB4', 'NM_005235.3', 'NP_005226.1'),
    ('MET', 'NM_000245.4', 'NP_000236.2'), ('CBL', 'NM_005188.4', 'NP_005179.2'),
    ('GRB2', 'NM_002086.5', 'NP_002077.1'), ('RAF1', 'NM_002880.4', 'NP_002871.1'),
    ('CTNNB1', 'NM_001904.4', 'NP_001895.1'), ('PDPK1', 'NM_002613.5', 'NP_002604.1'),
    ('RICTOR', 'NM_152756.5', 'NP_689969.2'), ('MTOR', 'NM_004958.4', 'NP_004949.1'),
    ('GSK3B', 'NM_001146156.2', 'NP_001139628.1'), ('TSC1', 'NM_000368.5', 'NP_000359.1'),
    ('TSC2', 'NM_000548.5', 'NP_000539.2'), ('PEBP1', 'NM_002567.4', 'NP_002558.1'),
    ('FOXO3', 'NM_001455.4', 'NP_001446.1'), ('RHEB', 'NM_005614.4', 'NP_005605.1'),
    ('RPTOR', 'NM_020761.3', 'NP_065812.1'), ('EIF4EBP1', 'NM_004095.4', 'NP_004086.1'),
    ('SOS1', 'NM_005633.4', 'NP_005624.2'), ('EIF4E', 'NM_001968.5', 'NP_001959.1'),
    ('IGF1R', 'NM_000875.5', 'NP_000866.1'), ('INSR', 'NM_000208.4', 'NP_000199.2'),
)
OLD_PARSER_SHA = 'd110f24bc4cd7164109b0be1fa4d82adb9448022ee809db2bba51c0067e82f60'


def checksum(text):
    return hashlib.sha256(text.encode()).hexdigest()


def one(items, reason):
    if len(items) != 1:
        raise ValueError(reason)
    return items[0]


def contracts_from_ledger(ledger, pairs):
    """Follow candidate index and both accessions from exactly the same row."""
    if len({p[0] for p in pairs}) != len(pairs) or len({p[1] for p in pairs}) != len(pairs):
        raise ValueError('Duplicate requested gene or RNA accession')
    result = []
    for symbol, rna_id, protein_id in pairs:
        if not re.fullmatch(r'NM_\d+\.\d+', rna_id) or not re.fullmatch(r'NP_\d+\.\d+', protein_id):
            raise ValueError('Versioned coding RefSeq pair required')
        entry = one([x for x in ledger['gene_entries'] if x['gene'] == symbol], 'Unique source-gene entry required')
        candidates = entry['summary_candidates']
        if len(candidates) != 1:
            raise ValueError('One retained MANE candidate required; no selection heuristic')
        row = one([x for x in ledger['selected_summary_rows'] if x['summary_record_index'] == candidates[0]],
                  'Unique retained MANE summary row required')
        if (row['symbol'], row['RefSeq_nuc'], row['RefSeq_prot']) != (symbol, rna_id, protein_id):
            raise ValueError('Frozen accession pair must belong to this same MANE row')
        rna = one([x for x in ledger['selected_fasta_records']['refseq_rna.fna.gz'] if x['accession'] == rna_id],
                  'Unique exact RNA FASTA record required')
        protein = one([x for x in ledger['selected_fasta_records']['refseq_protein.faa.gz'] if x['accession'] == protein_id],
                      'Unique exact protein FASTA record required')
        rc, pc = rna['composition'], protein['composition']
        if (rc.get('ambiguous_character_counts') or pc.get('unknown_or_nonstandard_amino_acid_counts')
                or pc.get('stop_character_count') or rc['canonical_base_counts'].get('U', 0)
                or set(rc['canonical_base_counts']) != set('ACGUT')
                or set(pc['standard_amino_acid_counts']) != set(AA)):
            raise ValueError('Unambiguous retained DNA-form RNA and standard protein required')
        gene_id = row['#NCBI_GeneID']
        if not re.fullmatch(r'GeneID:\d+', gene_id):
            raise ValueError('Exact NCBI Gene identifier required')
        result.append(dict(symbol=symbol, RNA_accession=rna_id, protein_accession=protein_id,
            GeneID=int(gene_id.split(':')[1]), taxon=9606,
            RNA_length=rc['length'], DNA_sha256=rc['sha256_normalized'],
            RNA_U_sha256=rna['rna_U_comparison_sha256'],
            RNA_U_counts={b: rc['canonical_base_counts']['T' if b == 'U' else b] for b in 'ACGU'},
            protein_length=pc['length'], protein_sha256=pc['sha256_normalized'],
            AA_counts=dict(pc['standard_amino_acid_counts']),
            MANE_pair={k: row[k] for k in ['RefSeq_nuc', 'RefSeq_prot', 'Ensembl_nuc', 'Ensembl_prot',
                                         'Ensembl_Gene', 'MANE_status', 'summary_record_index']}))
    return result


@lru_cache(maxsize=1)
def tools():
    """Reuse only two immutable ordinary-record arithmetic functions."""
    path = Path(__file__).resolve().parents[2]/'scripts/audit_pten_compatibility.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != OLD_PARSER_SHA:
        raise ValueError('Accepted parser/standard-code source changed')
    spec = importlib.util.spec_from_file_location('accepted_ordinary_cds', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.parse_genbank, module.translate


def validate_record(text, contract):
    """Reject unsupported biological exceptions instead of guessing an ORF."""
    lines = text.splitlines()
    if (sum(x.startswith('LOCUS ') for x in lines) != 1
            or len(re.findall(r'^LOCUS\s+[^\n]+\bmRNA\b', text, re.M)) != 1
            or sum(x.startswith('VERSION ') for x in lines) != 1
            or sum(x == '//' for x in lines) != 1 or any(lines[lines.index('//')+1:])
            or len(re.findall(r'^     CDS\s+', text, re.M)) != 1):
        raise ValueError('One complete record and one CDS required')
    if (set(re.findall(r'/gene="([^"]+)"', text)) != {contract['symbol']}
            or set(re.findall(r'/db_xref="GeneID:(\d+)"', text)) != {str(contract['GeneID'])}
            or set(re.findall(r'/db_xref="taxon:(\d+)"', text)) != {'9606'}):
        raise ValueError('Consistent exact human gene identity required')
    if (len(re.findall(r'/codon_start\b', text)) != 1
            or re.findall(r'/codon_start=(\d+)\s*$', text, re.M) != ['1']
            or len(re.findall(r'/transl_table\b', text)) != len(re.findall(r'/transl_table=(\d+)\s*$', text, re.M))
            or re.findall(r'/transl_table=(\d+)\s*$', text, re.M) not in [[], ['1']]
            or re.search(r'/(?:transl_except|exception|pseudo|pseudogene|ribosomal_slippage|trans_splicing)\b', text)):
        raise ValueError('Ordinary complete standard-code CDS required')
    parse, translate = tools(); parsed = parse(text)
    if (parsed['accession'], parsed['protein_id']) != (contract['RNA_accession'], contract['protein_accession']):
        raise ValueError('Exact NM-to-NP version linkage required')
    dna = parsed['sequence']; start, end = parsed['CDS_start_nt_1based'], parsed['CDS_end_nt_1based']
    coding = dna[start-1:end]
    if len(coding) < 6 or coding[:3] != 'ATG' or translate(coding[-3:]) != '*':
        raise ValueError('Complete AUG and terminal standard stop required')
    protein = translate(coding[:-3]); rna = dna.replace('T', 'U')
    if '*' in protein or set(protein)-set(AA) or protein != parsed['annotated_translation']:
        raise ValueError('Complete literal CDS must equal annotated translation')
    if (len(coding) != 3*contract['protein_length']+3 or len(protein) != contract['protein_length']
            or checksum(protein) != contract['protein_sha256']
            or {a: protein.count(a) for a in AA} != contract['AA_counts']):
        raise ValueError('Complete protein differs from same-row MANE digest/counts')
    if (len(dna) != contract['RNA_length'] or checksum(dna) != contract['DNA_sha256']
            or checksum(rna) != contract['RNA_U_sha256']
            or {b: rna.count(b) for b in 'ACGU'} != contract['RNA_U_counts']):
        raise ValueError('Whole RNA differs from same-row MANE digest/counts')
    return dict(contract, CDS_including_stop_1based=[start, end], coding_body_1based=[start, end-3],
        CDS_including_stop_nt=len(coding), coding_nt=len(coding)-3,
        coding_DNA_sha256=checksum(coding[:-3]), start_RNA='AUG', stop_RNA=coding[-3:].replace('T', 'U'),
        complete_encoding_matches_annotation_and_MANE=True, source_cell_isoform_assigned=False)


def records(text):
    """A complete concatenated GenBank response, without a response-order join."""
    current = []
    for line in text.splitlines(keepends=True):
        if not current and not line.strip():
            continue
        if not current and not line.startswith('LOCUS '):
            raise ValueError('GenBank record start required')
        if current and line.startswith('LOCUS '):
            raise ValueError('Unterminated GenBank record')
        current.append(line)
        if line.rstrip('\r\n') == '//':
            yield ''.join(current)
            current = []
    if current:
        raise ValueError('Unterminated GenBank response prefix')


def validate_batch(text, contracts):
    """Report all ordinary-record failures; never partially promote a batch."""
    expected = {c['RNA_accession']: c for c in contracts}
    if len(expected) != len(contracts) or not expected:
        raise ValueError('Unique frozen RNA contracts required')
    parsed, failures = {}, []
    try:
        for block in records(text):
            versions = re.findall(r'^VERSION\s+(\S+)', block, re.M)
            if len(versions) != 1 or versions[0] not in expected or versions[0] in parsed:
                raise ValueError('Duplicate, extra or absent exact VERSION')
            accession = versions[0]
            try:
                parsed[accession] = {'passed': True, 'facts': validate_record(block, expected[accession])}
            except (ValueError, KeyError, IndexError) as error:
                parsed[accession] = {'passed': False, 'failure': type(error).__name__+': '+str(error)}
    except ValueError as error:
        failures.append(str(error))
    missing = [n for n in expected if n not in parsed]
    if missing:
        failures.append('Missing exact records: '+','.join(missing))
    ordered = {n: parsed.get(n, {'passed': False, 'failure': 'Exact VERSION missing'}) for n in expected}
    return {'passed': not failures and all(r['passed'] for r in ordered.values()),
            'batch_failures': failures, 'records': ordered}
