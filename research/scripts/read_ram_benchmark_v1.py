"""Gated streaming well aggregates, with no CLI or implicit authorization.

The root orchestrator authenticates the frozen protocol and prediction seals
before passing authorized=True. Development interprets only day1; holdout only
days2/3. Other response characters are discarded, not resolved or buffered.
"""
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CORE_SHA = '7a43ba75f3bc440d1cc9678255a17abd64f8bb6d88d678c3ab8132af004d25c6'


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(262144), b''): checksum.update(chunk)
    return checksum.hexdigest()


if sha(ROOT/'scripts/ram_schema_access.py') != CORE_SHA:
    raise RuntimeError('Immutable SAX core identity')
spec = importlib.util.spec_from_file_location('ram_reader_immutable_core', ROOT/'scripts/ram_schema_access.py')
CORE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CORE)
ELIGIBLE = ('Imaging Media','EGF0.01ng/ml','EGF0.03164ng/ml','EGF0.1ng/ml',
            'EGF0.3164ng/ml','EGF1ng/ml','EGF3.164ng/ml','EGF10ng/ml','EGF31.64ng/ml')
FRAMES = tuple(range(20,42))
EXPECTED_ROWS = {'1':15677,'2':12067,'3':6735}
EXPECTED_WELLS = {'1':45,'2':41,'3':31}


def _access(phase, authorized):
    CORE.check(authorized is True, 'NUMERIC_ACCESS_NOT_AUTHORIZED')
    CORE.check(phase in {'development','holdout'}, 'PHASE')
    return {1} if phase == 'development' else {2,3}


class MetadataRows(CORE.SheetMetadata):
    """Extend the existing strict three-column parser with positional row data."""
    def __init__(self, strings):
        super().__init__('tx', strings)
        self.row_map = []

    def endElementNS(self, name, qname):
        super().endElementNS(name, qname)
        if name[1] == 'row' and self.row > 1:
            treatment, well, replicate = [CORE.cell_value(*self.cells[c], self.strings) for c in 'ABC']
            self.row_map.append((int(Decimal(replicate)), int(Decimal(well)), treatment))


def read_metadata(stream, shared_strings, guard=lambda: None):
    """Only TX metadata is interpreted; header validation precedes data rows."""
    handler = MetadataRows(shared_strings)
    CORE.parse_xml(stream, handler, CORE.LIMITS['metadata_XML_bytes'], guard)
    return {**handler.finish(), 'row_map':handler.row_map}


def _population(row_map):
    keys = sorted(set(tuple(row) for row in row_map if row[2] in ELIGIBLE))
    CORE.check(keys and all(rep in {1,2,3} for rep, _, _ in keys), 'WELL_POPULATION')
    # Well identity is metadata-derived before responses; one well cannot have
    # two labels within a replicate. No well is removed based on its outcomes.
    CORE.check(len({(rep,well) for rep,well,_ in keys}) == len(keys), 'WELL_LABEL_CONFLICT')
    index = {key:i for i,key in enumerate(keys)}
    cells = [0]*len(keys)
    for row in row_map:
        if tuple(row) in index: cells[index[tuple(row)]] += 1
    return keys, index, cells


def _number(text, row, column):
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',text) is None:
        raise CORE.AccessError('RESPONSE_NUMBER',row,column)
    try: value = float(text)
    except (ValueError, OverflowError): raise CORE.AccessError('RESPONSE_NUMBER', row, column) from None
    if not math.isfinite(value): raise CORE.AccessError('RESPONSE_NONFINITE', row, column)
    return value


class ResponseAggregates(CORE.ContentHandler):
    def __init__(self, row_map, phase):
        super().__init__()
        self.row_map = row_map
        self.days = {1} if phase == 'development' else {2,3}
        self.keys, self.indices, self.cells_per_well = _population(row_map)
        self.active = [rep in self.days for rep, _, _ in self.keys]
        self.sums = [[0.0]*len(FRAMES) for _ in self.keys]
        self.counts = [[0]*len(FRAMES) for _ in self.keys]
        self.row = self.last = 0
        self.capture = self.in_value = False
        self.buffer = []
        self.token_chars = 0
        self.header_columns = []
        self.seen = set()
        self.rows_hash = hashlib.sha256()

    def startElementNS(self, name, qname, attrs):
        tag = name[1]
        if tag == 'row':
            value = attrs.get((None,'r'), '')
            CORE.check(re.fullmatch(r'\d{1,7}',value) is not None, 'XML_ROW_ID')
            self.row = int(value)
            CORE.check(self.row == self.last+1 and self.row <= len(self.row_map)+1, 'XML_ROW_SEQUENCE')
            self.last = self.row
            self.rows_hash.update((value+'\n').encode())
            self.seen = set()
        elif tag == 'c':
            coordinate = attrs.get((None,'r'), '')
            match = re.fullmatch(r'([A-Z]{1,3})(\d{1,7})',coordinate)
            CORE.check(match is not None and int(match[2]) == self.row, 'XML_CELL_COORDINATE')
            self.column = match[1]
            frame = 0
            for letter in self.column: frame = 26*frame+ord(letter)-64
            if self.row == 1: self.header_columns.append(frame)
            key = tuple(self.row_map[self.row-2]) if self.row > 1 else None
            self.capture = key in self.indices and key[0] in self.days and frame in FRAMES
            self.in_value = False
            self.value_seen = False
            self.buffer = []
            self.token_chars = 0
            if self.capture:
                CORE.check(frame not in self.seen, 'XML_DUPLICATE_CELL')
                self.seen.add(frame)
                self.well_index, self.frame_index = self.indices[key], frame-FRAMES[0]
                # Shared strings, booleans, errors, inline text and cached
                # formulas are unsupported only for authorized selected cells.
                if attrs.get((None,'t'), '') not in {'','n'}:
                    raise CORE.AccessError('RESPONSE_TYPE', self.row, self.column)
        elif self.capture and tag in {'f','t'}:
            raise CORE.AccessError('RESPONSE_FORMULA_OR_TEXT', self.row, self.column)
        elif tag == 'v':
            if self.capture and self.value_seen:
                raise CORE.AccessError('RESPONSE_VALUE_SHAPE',self.row,self.column)
            self.value_seen = True
            self.in_value = self.capture

    def characters(self, content):
        if self.in_value:
            self.token_chars += len(content)
            if self.token_chars > 256: raise CORE.AccessError('RESPONSE_TOKEN_CAP', self.row, self.column)
            self.buffer.append(content)

    def endElementNS(self, name, qname):
        tag = name[1]
        if tag == 'v': self.in_value = False
        elif tag == 'c':
            if self.capture:
                text = ''.join(self.buffer).strip()
                if text:
                    value = _number(text,self.row,self.column)
                    i,j = self.well_index,self.frame_index
                    self.sums[i][j] += value
                    if not math.isfinite(self.sums[i][j]): raise CORE.AccessError('AGGREGATE_NONFINITE',self.row,self.column)
                    self.counts[i][j] += 1
            self.capture = self.in_value = False
            self.buffer = []
        elif tag == 'row' and self.row == 1:
            # C authenticated all190 labels and the complete file hash. Never
            # resolve ERK shared strings, including the header's string IDs.
            CORE.check(self.header_columns == list(range(1,191)), 'XML_HEADER_COORDINATES')

    def finish(self, phase):
        CORE.check(self.last == len(self.row_map)+1, 'ROW_COUNT')
        blanks = [[0]*len(FRAMES) for _ in self.keys]
        for i,active in enumerate(self.active):
            if active:
                CORE.check(all(n > 0 for n in self.counts[i]), 'EMPTY_WELL_FRAME')
                blanks[i] = [self.cells_per_well[i]-n for n in self.counts[i]]
        return {'phase':phase,'frames':list(FRAMES),'well_metadata':[list(k) for k in self.keys],
                'active_well_mask':self.active,'sums':self.sums,'counts':self.counts,'blanks':blanks,
                'selected_rows_by_replicate':{str(rep):sum(n for k,n in zip(self.keys,self.cells_per_well) if k[0]==rep) for rep in [1,2,3]},
                'selected_wells_by_replicate':{str(rep):sum(k[0]==rep for k in self.keys) for rep in [1,2,3]},
                'numeric_cells_converted':sum(map(sum,self.counts)),
                'inactive_response_values_interpreted':False,'inactive_zeros_are_placeholders_not_missingness':True,
                'positional_alignment_assumed':True,'row_ID_SHA256':self.rows_hash.hexdigest()}


def aggregate_response(stream, row_map, phase, authorized=False, guard=lambda: None):
    """Stream to fixed well/frame aggregates; no individual outcomes retained."""
    _access(phase,authorized)
    handler = ResponseAggregates(row_map,phase)
    CORE.parse_xml(stream,handler,CORE.LIMITS['inflated_XML_bytes'],guard)
    return handler.finish(phase)


def _parse_member(workbook, name, handler, cap, guard):
    CORE.safe_name(name)
    try:
        info = workbook.getinfo(name)
        CORE.check(info.file_size <= cap, 'XML_DECLARED_CAP')
        with workbook.open(info) as stream:
            CORE.parse_xml(stream,handler,cap,guard)
    except CORE.AccessError: raise
    except Exception: raise CORE.AccessError('WORKBOOK_MEMBER') from None


def read_benchmark(erk_path, tx_path, structural_manifest_path, phase, authorized=False,
                   expected=None, guard=lambda: None):
    """Root-only orchestration entry point; returns arrays and writes no files.

    expected has erk_SHA256, tx_SHA256, structural_SHA256. Root separately
    authenticates authorization/seal files and bounds the returned private JSON.
    """
    _access(phase,authorized)
    fields = {'erk_SHA256':Path(erk_path),'tx_SHA256':Path(tx_path),'structural_SHA256':Path(structural_manifest_path)}
    CORE.check(isinstance(expected,dict) and set(expected)==set(fields), 'SOURCE_HASH_CONTRACT')
    def authenticate():
        for name,path in fields.items():
            CORE.check(isinstance(expected[name],str) and re.fullmatch('[0-9a-f]{64}',expected[name]) is not None and sha(path)==expected[name], 'SOURCE_PIN')
        guard()
    authenticate()
    CORE.check(fields['structural_SHA256'].stat().st_size <= CORE.LIMITS['metadata_XML_bytes'], 'METADATA_CAP')
    try: facts = json.loads(fields['structural_SHA256'].read_text())
    except Exception: raise CORE.AccessError('STRUCTURAL_MANIFEST') from None
    CORE.check(facts['erk']['headers']==[f'df_erk{i}' for i in range(1,191)] and facts['tx']['headers']==['Treatment','Well of Origin','Replicate'], 'FROZEN_HEADERS')
    with zipfile.ZipFile(tx_path) as workbook:
        strings = CORE.SharedStrings()
        # Only the three-column metadata workbook may resolve all its strings.
        # Nonstandard shared-string paths fail closed rather than being guessed.
        if 'xl/sharedStrings.xml' in workbook.namelist():
            _parse_member(workbook,'xl/sharedStrings.xml',strings,CORE.LIMITS['metadata_XML_bytes'],guard)
        handler = MetadataRows(strings.values)
        _parse_member(workbook,facts['tx']['sheet_path'],handler,CORE.LIMITS['metadata_XML_bytes'],guard)
        metadata = {**handler.finish(),'row_map':handler.row_map}
    for key in ['data_rows','row_ID_SHA256','ordered_tx_metadata_SHA256','groups']:
        CORE.check(metadata[key]==facts['tx'][key], 'TX_METADATA_PIN')
    keys,_,cells = _population(metadata['row_map'])
    CORE.check({str(rep):sum(n for k,n in zip(keys,cells) if k[0]==rep) for rep in [1,2,3]}==EXPECTED_ROWS and
               {str(rep):sum(k[0]==rep for k in keys) for rep in [1,2,3]}==EXPECTED_WELLS, 'FROZEN_POPULATION')
    CORE.check(facts['erk']['data_rows']==metadata['data_rows'] and facts['erk']['row_ID_SHA256']==metadata['row_ID_SHA256'], 'POSITIONAL_ROW_MISMATCH')
    with zipfile.ZipFile(erk_path) as workbook:
        handler = ResponseAggregates(metadata['row_map'],phase)
        _parse_member(workbook,facts['erk']['sheet_path'],handler,CORE.LIMITS['inflated_XML_bytes'],guard)
        aggregates = handler.finish(phase)
    CORE.check(aggregates['row_ID_SHA256']==facts['erk']['row_ID_SHA256'], 'ERK_ROW_PIN')
    authenticate()
    return aggregates
