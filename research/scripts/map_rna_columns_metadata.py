#!/usr/bin/env python3
"""Link the12 reserved GSMs to exact original-file identifiers, without counts.

Original SRA filenames provide sample identifiers. Their exact match to the
processed header is recorded explicitly; no processor rename table is claimed.
"""

from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL_GSMS={f'GSM80429{tail}' for tail in ['71','72','75','79','81','82','85','89','91','92','95','99']}
NAME=re.compile(r'(MK60[567]-[1-9][0-9]*)-[ACGT]+-[ACGT]+_S[1-9][0-9]*_R[12]_001\.fastq\.gz')
PRIOR_METADATA_PROBES_BYTES=24225
PARENT_HEADER_COMPRESSED_PREFIX_BYTES=65536
TOTAL_METADATA_CAP=256*1024


def filename_metadata_link(raw,expected,header_columns):
    """Require one explicit linked package/run and one exact filename prefix."""
    if not header_columns or len(set(header_columns))!=len(header_columns):
        raise ValueError('Unique processed-column identifiers required')
    root=ET.fromstring(raw);packages=root.findall('EXPERIMENT_PACKAGE')
    if root.tag!='EXPERIMENT_PACKAGE_SET' or len(packages)!=1:
        raise ValueError('One unambiguous SRA experiment package required')
    package=packages[0];experiment=package.find('EXPERIMENT');sample=package.find('SAMPLE')
    runs=package.findall('RUN_SET/RUN')
    if (experiment is None or experiment.get('accession')!=expected['SRA_experiment']
            or sample is None or sample.get('alias')!=expected['GEO'] or len(runs)!=1
            or runs[0].get('accession')!=expected['SRA_run']):
        raise ValueError('Reserved GEO/experiment/run identity differs')
    external=lambda namespace:{(node.text or '').strip() for node in sample.findall('IDENTIFIERS/EXTERNAL_ID')
                                if node.get('namespace')==namespace}
    reference=runs[0].find('EXPERIMENT_REF')
    if (external('GEO')!={expected['GEO']} or external('BioSample')!={expected['BioSample']}
            or reference is None or reference.get('accession')!=expected['SRA_experiment']):
        raise ValueError('Explicit linked sample/BioSample/experiment metadata differs')
    filenames=sorted({node.get('filename') for node in runs[0].iter('SRAFile')
        if node.get('supertype')=='Original' and node.get('semantic_name')=='fastq'})
    if not filenames or any(not isinstance(name,str) or not NAME.fullmatch(name) for name in filenames):
        raise ValueError('Canonical original FASTQ identifiers required; no name guess')
    identifiers={NAME.fullmatch(name).group(1) for name in filenames}
    if len(identifiers)!=1 or not identifiers.issubset(header_columns):
        raise ValueError('Ambiguous or unmatched exact source filename identifier')
    return {'GEO':expected['GEO'],'SRA_experiment':expected['SRA_experiment'],
        'SRA_run':expected['SRA_run'],'BioSample':expected['BioSample'],
        'processed_column_identifier':next(iter(identifiers)),
        'original_fastq_filenames':filenames,'inferred_from_column_order':False,
        'explicit_processed_column_rename_table_found':False,
        'mapping_basis':'Exact original-filename sample identifier matches one processed header identifier; primary SRA package explicitly links GSM, BioSample, experiment and run.'}


def main():
    output=ROOT/'results/gse254479_column_crosswalk_v1.json'
    if output.exists():raise ValueError('Fresh metadata receipt required')
    selection_path=ROOT/'results/gse254479_protocol_gates_v1.json'
    header_path=ROOT/'results/gse254479_header_metadata_v1.json'
    paths=[selection_path,header_path,Path(__file__),ROOT/'tests/test_rna_column_metadata.py']
    pins={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    samples=json.loads(selection_path.read_text())['replicate_crosswalk']
    header=json.loads(header_path.read_text())
    if len(samples)!=12 or {record['GEO'] for record in samples}!=ORIGINAL_GSMS:
        raise ValueError('Original reserved12-sample selection must remain unchanged')
    columns=header['header_fields'][1:]
    if (header['header_fields'][0]!='Geneid' or len(columns)!=30
            or header['gene_rows_decoded_displayed_or_retained']!=0):
        raise ValueError('Pinned header-only scope differs')
    consumed=PRIOR_METADATA_PROBES_BYTES+PARENT_HEADER_COMPRESSED_PREFIX_BYTES
    links=[];started=time.monotonic()
    for record in samples:
        if time.monotonic()-started>120:raise TimeoutError('Bounded metadata pass exceeded120s')
        url=('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=sra&id='
             +record['SRA_experiment']+'&retmode=xml')
        cap=min(32768,TOTAL_METADATA_CAP-consumed)
        if cap<=0:raise ValueError('Combined metadata network cap exhausted')
        with urllib.request.urlopen(url,timeout=30) as response:raw=response.read(cap)
        consumed+=len(raw)
        if len(raw)==cap:raise ValueError('Source reaches metadata read cap; do not fetch more')
        link=filename_metadata_link(raw,record,columns)
        link.update({'primary_url':url,'response_bytes':len(raw),
            'fresh_response_sha256':hashlib.sha256(raw).hexdigest(),
            'raw_metadata_response_retained':False,
            'selected_title':record['title'],'biological_replicate_label':record['biological_replicate_label'],
            'EGF_elapsed_hours':record['EGF_elapsed_hours']})
        links.append(link)
        time.sleep(.35)
    if len({link['processed_column_identifier'] for link in links})!=12:
        raise ValueError('Reserved sample mapping is not one-to-one')
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=pins[str(path.relative_to(ROOT))]:
            raise ValueError('Metadata selection/header/extractor changed during acquisition')
    report={'schema_version':1,'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'status':'PRIMARY_SRA_ORIGINAL_FILENAME_IDENTITY_CROSSWALK_NO_OUTCOME_ACCESS',
        'dataset':'GSE254479','unchanged_original_GSM_selection':sorted(ORIGINAL_GSMS),
        'input_and_code_sha256':pins,'links':links,'unique_reserved_column_links':12,
        'network_bytes_including_prior_probes_and_parent_header_prefix':consumed,
        'network_cap_bytes':TOTAL_METADATA_CAP,'prior_probe_bytes':PRIOR_METADATA_PROBES_BYTES,
        'parent_header_prefix_bytes_conservatively_included':PARENT_HEADER_COMPRESSED_PREFIX_BYTES,
        'new_metadata_response_bytes':sum(link['response_bytes'] for link in links),
        'mapping_limit':'This authenticates exact shared sample identifiers through original FASTQ filenames, not an explicit processor-supplied column rename table or correctness of expression values.',
        'gene_rows_or_numeric_expression_targets_accessed':0,'FASTQ_or_matrix_payloads_acquired':0,
        'count_scale_or_gene_inclusion_inferred':False,'hypothesis_or_observer_selected':False,
        'source_RNA_or_protein_models_run':False,'native_sources_modified':False,
        'runtime_seconds':time.monotonic()-started}
    raw=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)>32768:raise ValueError('Compact metadata receipt exceeds32KiB')
    output.write_bytes(raw)
    print(json.dumps({'output':str(output),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
        'matched_columns':[link['processed_column_identifier'] for link in links],
        'combined_network_bytes':consumed}),flush=True)


if __name__=='__main__':main()
