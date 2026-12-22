"""Retained-data processing-feature evidence and bounded private source bundle."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    spec=importlib.util.spec_from_file_location('srsf6_final_'+Path(name).stem,ROOT/name)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    resolution=ROOT/'results/srsf6_reference_resolution_v1.json'
    if sha(resolution)!='348827aa3907d597f458bbd6f3e65e2e7809abfe8b24f1bae62ade0f40897796':raise ValueError('Exact completed reference audit required')
    report=json.loads(resolution.read_text());private=Path(report['private_source_prefix'])
    old=json.loads((ROOT/'results/srsf6_reference_identity_v2.json').read_text())
    sources={name:row['SHA256'] for name,row in old['official_source_receipts'].items()}
    sources['annotated_protein.fasta']=report['protein_source_receipt']['SHA256']
    for name,value in sources.items():
        if sha(private/name)!=value:raise ValueError('Raw primary source changed')
    records=load('src/vhcell/isosplicer_references.py').genbank_records((private/'transcripts.gb').read_text())
    features=load('src/vhcell/srsf6_reference_features.py')
    annotation={accession:features.processing_features(row['raw_record']) for accession,row in records.items()}
    if annotation['NM_006275.5']!=[{'type':'regulatory','location':'3725..3730','regulatory_class':'polyA_signal_sequence'},
                                   {'type':'polyA_site','location':'3747'}] or annotation['NR_034009.1']:
        raise ValueError('Observed explicit processing features differ; preserve before interpretation')
    bundle=load('src/vhcell/isosplicer_raw_archive.py').archive_raw_files(private,
        [private/name for name in sources],private/'primary_sources.tar.gz',32768)
    output=ROOT/'results/srsf6_reference_feature_context_v1.json'
    body={'schema':'vhcell.srsf6_reference_feature_context.v1','audit_completed':True,
        'resolution_SHA256':sha(resolution),'primary_processing_features':annotation,
        'NM_exact_site_delimited_segment':'RefSeqbases1..3747 exactlyequal sourcegenomicexons;8literalAs follow the explicitlyannotatedpolyA_site3747.',
        'NR_extension_boundary':'The4023nt record has8terminalAs beyond the4015nt genomic-exonbody, withno explicitpolyA feature inthis retainedNR record; mechanism remainsunassigned.',
        'no_reference_bases_trimmed_or_replacements_fetched':True,'polyA_kinetics_or_metabolic_cost_assigned':False,
        'private_primary_source_bundle':dict(bundle,path=str(private/'primary_sources.tar.gz'),durable_copy_created=False),
        'private_original_source_bytes':sum((private/name).stat().st_size for name in sources),
        'native_model_or_SSA_calls':0,'new_HTTP_requests':0,'finalization_script_SHA256':sha(__file__)}
    encoded=(json.dumps(body,indent=2)+'\n').encode()
    if len(encoded)>16384:raise ValueError('Compact feature-context receipt required')
    with output.open('xb') as handle:handle.write(encoded)
    print(json.dumps({'feature_receipt_SHA256':sha(output),'private_bundle_bytes':bundle['bytes'],'new_HTTP_requests':0}))


if __name__=='__main__':main()
