"""Consumed-table conformance for the pinned isosplicer topology functions.

The exact source functions execute with read_excel explicitly replaced by a
copy of an authenticated DataFrame and a species-name recorder. No pyLM import,
reaction construction, Excel IO, parameter workbook or stochastic run occurs.
The Code and Data deposit is CC BY 4.0, Zane Thornburg, Zenodo 20496770.
"""
import ast
from contextlib import redirect_stdout
import hashlib
import io
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

SOURCE_SHA256 = 'b23eb6bf91966e28e660db0955b1bfbea760a5a6c6ba919e7b4bcd33f25774d2'
FUNCTIONS = {'getGeneData', 'getIsoforms', 'getSpliceSiteIdx', 'getAllowedSplicePairs', 'index_to_letter'}
CONSUMED_COLUMNS = ['Feature', 'Start', 'End', 'Strand', 'transcript_id']


def selected_functions(source, *, expected_sha256):
    """Compile only five unchanged top-level definitions after source hashing."""
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError('Pinned source identity required')
    tree = ast.parse(source.decode('utf-8'))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            if node.decorator_list or node.name in {item.name for item in selected}:
                raise ValueError('Selected function decorators or duplicate names are unsupported')
            selected.append(node)
        elif not isinstance(node, ast.FunctionDef):
            # Ignored top-level code must not rebind a selected function. The
            # pinned module has unrelated imports, all of which stay unexecuted.
            assigned = {item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)}
            imported = {item.asname or item.name.split('.')[0] for item in ast.walk(node) if isinstance(item, ast.alias)}
            if (assigned | imported) & FUNCTIONS:
                raise ValueError('Selected function name is shadowed by top-level code')
    if {node.name for node in selected} != FUNCTIONS:
        raise ValueError('Exactly the five selected topology definitions are required')
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {'np': np, 'pd': None}
    exec(compile(module, '<pinned-isosplicer-topology-functions>', 'exec'), namespace)
    return namespace, {'source_sha256': expected_sha256, 'selected_function_count': len(selected),
        'selected_AST_sha256': hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest(),
        'top_level_imports_executed': 0}


def _validate_table(frame, gene_id):
    if not isinstance(gene_id, str) or not gene_id or not gene_id.isalnum():
        raise ValueError('A simple explicit gene identifier is required')
    if not isinstance(frame, pd.DataFrame) or not set(CONSUMED_COLUMNS) <= set(frame.columns) or frame.columns.has_duplicates:
        raise ValueError('Unique source model-consumed table columns required')
    if len(frame) < 3 or set(frame['Feature']) != {'gene', 'exon'} or sum(frame['Feature'] == 'gene') != 1:
        raise ValueError('One gene row and at least two exon rows required')
    if len(set(frame['Strand'])) != 1 or frame['Strand'].iloc[0] not in {'+', '-'}:
        raise ValueError('One explicit gene strand required')
    coordinates = []
    for start, end in zip(frame['Start'], frame['End']):
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in (start, end)):
            raise ValueError('Integer consumed coordinates required')
        if not 0 <= start < end <= 2**63-1:
            raise ValueError('Positive-length ordered int64 intervals required')
        coordinates.append((int(start), int(end)))
    gene = coordinates[list(frame['Feature']).index('gene')]
    if any(not gene[0] <= start < end <= gene[1] for start, end in coordinates):
        raise ValueError('Every exon must lie inside the gene interval')
    for feature, transcript in zip(frame['Feature'], frame['transcript_id']):
        if feature == 'exon' and (not isinstance(transcript, str) or not transcript or transcript == 'NA'):
            raise ValueError('Explicit exon transcript identities required')


def topology_from_table(source, frame, *, gene_id):
    """Execute source topology only; do not claim an actual Excel roundtrip."""
    _validate_table(frame, gene_id)
    namespace, provenance = selected_functions(source, expected_sha256=SOURCE_SHA256)
    source_path = 'authenticated-table-only/'+gene_id+'.xlsx'
    reads, species = [], []

    def read_excel(path):
        if path != source_path:
            raise ValueError('Unexpected source table path')
        reads.append(path)
        return frame.copy(deep=True)

    def define_species(names):
        if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names):
            raise ValueError('Only source species-name recording is supported')
        species.extend(names)

    namespace['pd'] = SimpleNamespace(read_excel=read_excel)
    genes = {}
    with redirect_stdout(io.StringIO()) as captured:
        namespace['getGeneData']('authenticated-table-only/', gene_id, genes, mID=1)
        namespace['getIsoforms'](SimpleNamespace(defineSpecies=define_species), genes,
                                 'authenticated-table-only/', gene_id, mID=1)
    if reads != [source_path, source_path]:
        raise ValueError('Exactly two explicitly replaced source read_excel calls required')
    gene = genes[gene_id]
    volume = float(gene['mRNAV'])
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError('Finite positive source volume formula required')
    return {'passed': True, 'gene_id': gene_id, 'gene_length_nt': int(gene['length']),
        'sites_nt': [int(site) for site in gene['sites']], 'site_labels': list(gene['top']),
        'site_indices': {kind: {str(site): int(index) for site, index in mapping.items()}
                         for kind, mapping in gene['siteidx'].items()},
        # Source iterates transcript sets; canonicalize reporting order only,
        # retaining duplicate topology/species calls rather than choosing IDs.
        'isoform_label_sets': sorted([list(topology) for topology in gene['isoforms']]),
        'allowed_splice_pairs': sorted([list(pair) for pair in gene['allowedSplicePairs']]),
        'defined_species': sorted(species), 'source_mRNA_volume_L': volume,
        'source_function_provenance': provenance,
        'source_read_excel_replacement': {'calls': len(reads), 'actual_Excel_IO_calls': 0,
             'mode': 'Authenticated DataFrame deep copy; no physical XLSX file read or written'},
        'source_print_bytes_discarded': len(captured.getvalue().encode()),
        'source_topology_list_order_claimed_stable': False,
        'native_engine_or_SSA_calls': 0, 'kinetic_parameters_read': 0,
        'cell_specific_isoform_expression_inferred': False}
