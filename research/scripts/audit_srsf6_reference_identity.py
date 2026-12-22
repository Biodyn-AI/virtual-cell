"""Bounded official reference acquisition/identity audit; no biological model run.

Reuse the existing pure FASTA/CDS/standard-code helpers. Raw primary records
stay in one fresh RAM prefix; compact provenance/results are written durably.
No RNA/protein resource task or expression fraction is inferred.
"""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
BASE='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?'
ACCESSIONS={'NM_006275.5','NR_034009.1'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    spec=importlib.util.spec_from_file_location('srsf6_'+Path(name).stem,ROOT/name)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    output=ROOT/'results/srsf6_reference_identity_v2.json'
    if output.exists():raise ValueError('Preserve previous audit')
    os.umask(0o077);receipts={};attempts=[];body_bytes=0;private=None;inputs={}
    report={'passed':False,'failure':None,'native_model_or_SSA_calls':0,'cost_coupling_or_expression_fractions_inferred':False}
    try:
        visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if (visible+3*1024**2+128*1024>=1024**3 or available<6*1024**3
                or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<1024**3):
            raise RuntimeError('Metadata phase resource floors')
        private=Path(tempfile.mkdtemp(prefix='vhcell-srsf6-reference-',dir='/run/user/1000'));private.chmod(0o700)
        inputs={name:sha(ROOT/name) for name in ['scripts/audit_srsf6_reference_identity.py',
            'src/vhcell/isosplicer_references.py','tests/test_isosplicer_references.py',
            'scripts/audit_pten_isoforms.py','scripts/audit_pten_compatibility.py',
            'runs/isosplicer_gtf_stream_v5/gene_rows.json','runs/isosplicer_topology_v1/topology.json']}
        if (inputs['runs/isosplicer_gtf_stream_v5/gene_rows.json']!='d5c25cceff47bee926ed2340aba160f512623623dad2454607f45449efd4e8a5'
                or inputs['runs/isosplicer_topology_v1/topology.json']!='a3d7998277aed0a127cdd294a5c97187b5a8212284e93238088e1faef6a813f3'):
            raise ValueError('Exact accepted canonical annotation/topology required')
        reference=load('src/vhcell/isosplicer_references.py')
        transcript_paths,splice_genomic,genbank_records=reference.transcript_paths,reference.splice_genomic,reference.genbank_records
        fasta=load('scripts/audit_pten_isoforms.py');code=load('scripts/audit_pten_compatibility.py')
        annotation_path=ROOT/'runs/isosplicer_gtf_stream_v5/gene_rows.json';topology_path=ROOT/'runs/isosplicer_topology_v1/topology.json'
        annotation=json.loads(annotation_path.read_text());topology=json.loads(topology_path.read_text())
        if not annotation['passed'] or not topology['passed']:raise ValueError('Accepted source annotation/topology required')
        mapping=transcript_paths(annotation['rows'],topology,'SRSF6')
        if set(mapping['transcripts'])!=ACCESSIONS or mapping['chromosome']!='NC_000020.11' or mapping['gene_end_exclusive']-mapping['gene_start_0based']!=5742:
            raise ValueError('Exact registered SRSF6 source context required')
        report['annotation_mapping']=mapping

        def fetch(name,parameters,cap):
            nonlocal body_bytes
            url=BASE+urllib.parse.urlencode(parameters)
            request=urllib.request.Request(url,headers={'User-Agent':'VirtualHumanCell-reference-audit/0.1','Accept-Encoding':'identity'})
            started=datetime.now(timezone.utc).isoformat()
            attempts.append({'asset':name,'url':url,'started_UTC':started,'body_cap':cap})
            with urllib.request.urlopen(request,timeout=25) as response:
                if response.status!=200 or urllib.parse.urlsplit(response.geturl()).hostname!='eutils.ncbi.nlm.nih.gov':raise ValueError('Exact official HTTPS source required')
                size=response.headers.get('Content-Length')
                if size is not None and int(size)>cap:raise ValueError('Source asset exceeds request cap before body read')
                body=response.read(cap+1);body_bytes+=len(body)
                headers={key:response.headers.get(key) for key in ['Content-Type','Content-Length','Last-Modified','ETag']}
            receipts[name]={'url':url,'retrieved_UTC':started,'HTTP_body_bytes':len(body),
                'SHA256':hashlib.sha256(body).hexdigest(),'headers':headers,'request_body_cap':cap,
                'scope':'Acquisition identity, not a publisher-provided checksum.'}
            with (private/name).open('xb') as handle:handle.write(body)
            if len(body)>cap or body_bytes>256*1024:raise ValueError('Bounded public-source body budget exceeded')
            if sum(p.stat().st_size for p in private.iterdir() if p.is_file())>2*1024**2:raise ValueError('Private source byte cap')
            return body.decode('utf-8')

        ids=','.join(sorted(ACCESSIONS))
        gb=fetch('transcripts.gb',{'db':'nuccore','id':ids,'rettype':'gbwithparts','retmode':'text'},65536)
        records=genbank_records(gb)
        if set(records)!=ACCESSIONS:raise ValueError('Requested versioned transcript records changed')
        transcripts=fasta.parse_fasta(fetch('transcripts.fasta',{'db':'nuccore','id':ids,'rettype':'fasta','retmode':'text'},12288))
        if set(transcripts)!=ACCESSIONS:raise ValueError('Requested FASTA accession/version changed')
        gstart,gstop=mapping['gene_start_0based']+1,mapping['gene_end_exclusive']
        genome=fasta.parse_fasta(fetch('genomic_span.fasta',{'db':'nuccore','id':'NC_000020.11','seq_start':gstart,'seq_stop':gstop,'strand':1,'rettype':'fasta','retmode':'text'},7168))
        expected_region=f'NC_000020.11:{gstart}-{gstop}'
        if set(genome)!={expected_region}:raise ValueError('Exact bounded genomic reference region required')
        genomic=code.dna_alphabet(genome[expected_region]['sequence'])
        if len(genomic)!=5742:raise ValueError('Genomic span length mismatch')
        report['reference_sequences']={}
        for accession,entry in records.items():
            sequence=code.dna_alphabet(transcripts[accession]['sequence'])
            if sequence!=entry['sequence']:raise ValueError('FASTA/GenBank sequence mismatch: '+accession)
            spliced=splice_genomic(genomic,mapping['gene_start_0based'],mapping['transcripts'][accession]['exons_0based_halfopen'],'+')
            equal=spliced==sequence
            report['reference_sequences'][accession]={'length':len(sequence),'DNA_alphabet_SHA256':hashlib.sha256(sequence.encode()).hexdigest(),
                'RNA_U_SHA256':hashlib.sha256(sequence.replace('T','U').encode()).hexdigest(),'genomic_exon_concatenation_exact':equal,
                'source_exon_length':len(spliced),'CDS_locations':entry['CDS_locations'],'protein_ids':entry['protein_ids'],
                'RefSeq_definition_first_line':entry['definition']}
            if not equal:
                report['reference_sequences'][accession]['first_mismatches']=[{'position_1based':i+1,'genomic_spliced':a,'RefSeq':b} for i,(a,b) in enumerate(zip(spliced,sequence)) if a!=b][:20]
                raise ValueError('Source exon sequence and exact RefSeq differ; no trimming/realignment applied: '+accession)
        coding=code.parse_genbank(records['NM_006275.5']['raw_record'])
        if len(records['NR_034009.1']['CDS_locations']) or records['NR_034009.1']['protein_ids']:
            raise ValueError('NR record has unexpected annotated CDS/protein; preserve discrepancy')
        protein_id=coding['protein_id']
        if re.fullmatch(r'NP_\d+\.\d+',protein_id) is None:raise ValueError('Versioned annotated RefSeq protein required')
        proteins=fasta.parse_fasta(fetch('annotated_protein.fasta',{'db':'protein','id':protein_id,'rettype':'fasta','retmode':'text'},4096))
        if set(proteins)!={protein_id}:raise ValueError('Exact annotated protein accession required')
        peptide=proteins[protein_id]['sequence'];fasta.protein_record(protein_id,peptide)
        cds=coding['sequence'][coding['CDS_start_nt_1based']-1:coding['CDS_end_nt_1based']]
        translated=code.translate(cds)
        if (coding['transl_except_annotations'] or translated!=peptide+'*' or coding['annotated_translation']!=peptide):
            raise ValueError('Literal standard-code/annotated/protein reference translation disagreement')
        report['coding_reference']={'RNA':'NM_006275.5','protein':protein_id,'CDS_1based_inclusive':[coding['CDS_start_nt_1based'],coding['CDS_end_nt_1based']],
            'protein_length':len(peptide),'protein_SHA256':hashlib.sha256(peptide.encode()).hexdigest(),'annotated_and_literal_table1_translation_exact':True}
        report['noncoding_reference']={'RNA':'NR_034009.1','annotated_CDS_count':0,'annotated_protein_ids':[],
            'meaning':'No annotated protein product is supplied by this exact RefSeq record; no assertion that all unannotated translation is impossible.'}
        report['genomic_reference']={'accession_region':expected_region,'length':len(genomic),'DNA_SHA256':hashlib.sha256(genomic.encode()).hexdigest()}
        report['passed']=True
    except BaseException as error:report['failure']={'type':type(error).__name__,'message':str(error)}
    finally:
        unchanged=all(sha(ROOT/name)==value for name,value in inputs.items())
        if not unchanged:
            report['passed']=False;report['failure']={'type':'IntegrityError','message':'Audit input changed'}
        report.update({'private_source_prefix':str(private) if private else None,'official_source_receipts':receipts,
            'input_SHA256':inputs,'inputs_unchanged_at_exit':unchanged,
            'request_attempts':attempts,'HTTP_body_bytes_received':body_bytes,'maximum_planned_body_bytes':89088,
            'transport_scope':'Measured HTTP bodies; TLS/wire overhead not instrumented. Four requests at most, no retries; payload ceilings leave substantial headroom below256KiB.',
            'audit_script_SHA256':sha(__file__)})
        encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
        if len(encoded)>65536:raise ValueError('Compact durable audit cap')
        with output.open('xb') as handle:handle.write(encoded)
        print(json.dumps({'passed':report['passed'],'failure':report['failure'],'private':report['private_source_prefix'],'HTTP_body_bytes':body_bytes,'receipt_SHA256':sha(output)}))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
