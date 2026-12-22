"""Complete reference interpretation from retained records plus planned protein.

The failed exact RNA-identity gate remains unchanged. No sequence is trimmed,
replaced, realigned or coupled to a model. Only the previously unmade fourth
official request (annotated protein, <=4096B) is permitted here.
"""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    spec=importlib.util.spec_from_file_location('srsf6_retained_'+Path(name).stem,ROOT/name)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    output=ROOT/'results/srsf6_reference_resolution_v1.json'
    if output.exists():raise ValueError('Preserve previous interpretation')
    previous=ROOT/'results/srsf6_reference_identity_v2.json';old=json.loads(previous.read_text())
    if sha(previous)!='550efc93837064bd6f3ef9b30e5a5a550d013b942cf188b4e6e6c886921cd1f6':raise ValueError('Exact failed gate required')
    for name,value in old['input_SHA256'].items():
        if sha(ROOT/name)!=value:raise ValueError('Original identity-audit input changed: '+name)
    private=Path(old['private_source_prefix'])
    for name,row in old['official_source_receipts'].items():
        if sha(private/name)!=row['SHA256'] or (private/name).stat().st_size!=row['HTTP_body_bytes']:raise ValueError('Retained primary source changed')
    reference=load('src/vhcell/isosplicer_references.py');fasta=load('scripts/audit_pten_isoforms.py');code=load('scripts/audit_pten_compatibility.py')
    records=reference.genbank_records((private/'transcripts.gb').read_text())
    transcripts=fasta.parse_fasta((private/'transcripts.fasta').read_text());genomic_records=fasta.parse_fasta((private/'genomic_span.fasta').read_text())
    mapping=old['annotation_mapping'];region='NC_000020.11:43457864-43463605'
    if set(records)!=set(mapping['transcripts']) or set(genomic_records)!={region}:raise ValueError('Retained reference set changed')
    genomic=code.dna_alphabet(genomic_records[region]['sequence']);comparisons={}
    for accession,row in sorted(records.items()):
        sequence=code.dna_alphabet(transcripts[accession]['sequence'])
        if sequence!=row['sequence']:raise ValueError('GenBank/FASTA disagreement')
        assembled=reference.splice_genomic(genomic,mapping['gene_start_0based'],mapping['transcripts'][accession]['exons_0based_halfopen'],'+')
        difference=code.sequence_difference_region(assembled,sequence)
        replacements=re.findall(r'\[WARNING\].*?replaced by\s+(\w+_\d+\.\d+)',row['raw_record'],re.S)
        comparisons[accession]={'source_species':mapping['transcripts'][accession]['source_species'],
            'genomic_spliced_length':len(assembled),'RefSeq_length':len(sequence),'exact_full_RNA_equal':assembled==sequence,
            'DNA_RefSeq_SHA256':hashlib.sha256(sequence.encode()).hexdigest(),
            'RNA_U_RefSeq_SHA256':hashlib.sha256(sequence.replace('T','U').encode()).hexdigest(),
            'DNA_genomic_spliced_SHA256':hashlib.sha256(assembled.encode()).hexdigest(),
            'RNA_U_genomic_spliced_SHA256':hashlib.sha256(assembled.replace('T','U').encode()).hexdigest(),
            'literal_prefix_suffix_difference':difference,'primary_record_replacement_warning':replacements,
            'annotated_CDS_locations':row['CDS_locations'],'annotated_protein_ids':row['protein_ids']}
    coding=code.parse_genbank(records['NM_006275.5']['raw_record']);protein_id=coding['protein_id']
    if protein_id!='NP_006266.2' or coding['transl_except_annotations']:raise ValueError('Annotated simple standard-code protein reference differs')
    nr=records['NR_034009.1']
    if nr['CDS_locations'] or nr['protein_ids']:raise ValueError('NR record has unexpected annotated coding product')
    # Classification is supported by these exact primary-record words, not
    # merely by gene_biotype or accession prefix. No general nontranslation claim.
    normalized=' '.join(nr['raw_record'].lower().split())
    if 'non-coding rna' not in normalized or 'candidate for nonsense-mediated mrna decay' not in normalized:
        raise ValueError('Primary noncoding/NMD-candidate evidence differs')
    url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?'+urllib.parse.urlencode({'db':'protein','id':protein_id,'rettype':'fasta','retmode':'text'})
    protein_path=private/'annotated_protein.fasta'
    if protein_path.exists():raise ValueError('No automatic repeated source request')
    report={'audit_completed':False,'failure':None,'exact_full_source_RefSeq_RNA_identity_passed':False,
        'reference_comparisons':comparisons,'original_failed_gate_preserved_SHA256':sha(previous),
        'source_annotation_mapping':mapping,'source_or_reference_sequence_modified':False,
        'native_model_or_SSA_calls':0,'RNA_protein_cost_coupling_authorized':False,'MCF10A_isoform_fractions_inferred':False}
    try:
        request=urllib.request.Request(url,headers={'User-Agent':'VirtualHumanCell-reference-audit/0.1','Accept-Encoding':'identity'})
        with urllib.request.urlopen(request,timeout=25) as response:
            if response.status!=200 or urllib.parse.urlsplit(response.geturl()).hostname!='eutils.ncbi.nlm.nih.gov':raise ValueError('Official protein endpoint required')
            if response.headers.get('Content-Length') is not None and int(response.headers['Content-Length'])>4096:raise ValueError('Protein body cap before read')
            body=response.read(4097)
        with protein_path.open('xb') as handle:handle.write(body)
        if len(body)>4096:raise ValueError('Protein source body cap')
        proteins=fasta.parse_fasta(body.decode('utf-8'))
        if set(proteins)!={protein_id}:raise ValueError('Exact versioned annotated protein required')
        peptide=proteins[protein_id]['sequence'];fasta.protein_record(protein_id,peptide)
        cds=coding['sequence'][coding['CDS_start_nt_1based']-1:coding['CDS_end_nt_1based']]
        if code.translate(cds)!=peptide+'*' or coding['annotated_translation']!=peptide:raise ValueError('Exact CDS/annotated/protein translation disagreement')
        genome_rna=reference.splice_genomic(genomic,mapping['gene_start_0based'],mapping['transcripts']['NM_006275.5']['exons_0based_halfopen'],'+')
        genome_cds=genome_rna[coding['CDS_start_nt_1based']-1:coding['CDS_end_nt_1based']]
        report['coding_reference']={'RNA':'NM_006275.5','protein':protein_id,'CDS_1based_inclusive':[coding['CDS_start_nt_1based'],coding['CDS_end_nt_1based']],
            'peptide_length':len(peptide),'protein_SHA256':hashlib.sha256(peptide.encode()).hexdigest(),
            'literal_table1_and_GenBank_translation_equals_protein_FASTA':True,'source_genomic_exon_CDS_equals_RefSeq_CDS':genome_cds==cds}
        report['noncoding_reference']={'RNA':'NR_034009.1','source_counter':'m_SRSF6_AaBbCcDdEeFf',
            'primary_record_class':'non-coding RNA','primary_record_NMD_candidate':True,
            'annotated_CDS_count':0,'annotated_protein_ids':[],
            'limit':'RefSeq does not represent a protein product for this transcript; this is not a claim that any unannotated translation is impossible.'}
        report['protein_source_receipt']={'url':url,'retrieved_UTC':datetime.now(timezone.utc).isoformat(),
            'HTTP_body_bytes':len(body),'SHA256':sha(protein_path),'publisher_checksum':False}
        report['total_source_requests_in_phase']=len(old['request_attempts'])+1
        report['total_HTTP_body_bytes_in_phase']=old['HTTP_body_bytes_received']+len(body)
        report['audit_completed']=True
    except BaseException as error:report['failure']={'type':type(error).__name__,'message':str(error)}
    finally:
        report['private_source_prefix']=str(private);report['resolution_script_SHA256']=sha(__file__)
        report['interpretation']='Distinct complete RNA references are retained as such. No terminal bases are trimmed or relabeled as physiological poly(A); no replacement accession is fetched/substituted.'
        encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
        if len(encoded)>65536:raise ValueError('Compact resolution cap')
        with output.open('xb') as handle:handle.write(encoded)
        print(json.dumps({'audit_completed':report['audit_completed'],'failure':report['failure'],'receipt_SHA256':sha(output),
            'full_RNA_exact_identity':False,'total_HTTP_body_bytes':report.get('total_HTTP_body_bytes_in_phase')}))
    if not report['audit_completed']:raise SystemExit(1)


if __name__=='__main__':main()
