#!/usr/bin/env python3
"""Authenticate one retained versioned DUSP6 record and its MANE encoding."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from audit_pten_compatibility import parse_genbank, translate

PINS = {
    'artifacts/dusp6_reference_v1/NM_001946.4.gb': 'bde2d71d9314123176e75e367f0184a7e3a4d833e102f9cd72677c49918d141e',
    'results/mane_sequence_audit.json': 'd26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
    'scripts/audit_pten_compatibility.py': 'd110f24bc4cd7164109b0be1fa4d82adb9448022ee809db2bba51c0067e82f60',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Preserve existing reference evidence')
    for path, expected in PINS.items():
        if digest(path) != expected:
            raise ValueError('Pinned reference/helper changed: '+path)
    reference = parse_genbank(Path('artifacts/dusp6_reference_v1/NM_001946.4.gb').read_text())
    if reference['accession']!='NM_001946.4' or reference['protein_id']!='NP_001937.2':
        raise ValueError('DUSP6 accession linkage changed')
    mane=json.loads(Path('results/mane_sequence_audit.json').read_text())
    rows=[row for row in mane['selected_summary_rows'] if row['symbol']=='DUSP6']
    if len(rows)!=1 or rows[0]['RefSeq_nuc']!='NM_001946.4' or rows[0]['RefSeq_prot']!='NP_001937.2':
        raise ValueError('DUSP6 MANE pair changed')
    row=rows[0]
    rna=next(x for x in mane['selected_fasta_records']['refseq_rna.fna.gz'] if x['accession']==reference['accession'])
    protein=next(x for x in mane['selected_fasta_records']['refseq_protein.faa.gz'] if x['accession']==reference['protein_id'])
    sequence=reference['sequence']
    dna_sha=hashlib.sha256(sequence.encode()).hexdigest()
    rna_sha=hashlib.sha256(sequence.replace('T','U').encode()).hexdigest()
    if dna_sha!=rna['composition']['sha256_normalized'] or rna_sha!=rna['rna_U_comparison_sha256']:
        raise ValueError('Versioned RNA body differs from the immutable MANE ledger')
    start,end=reference['CDS_start_nt_1based'],reference['CDS_end_nt_1based']
    coding=sequence[start-1:end]
    if translate(coding[-3:])!='*':raise ValueError('Complete annotated terminal stop required')
    encoded=translate(coding[:-3])
    encoded_sha=hashlib.sha256(encoded.encode()).hexdigest()
    if (encoded!=reference['annotated_translation'] or encoded_sha!=protein['composition']['sha256_normalized']
            or len(encoded)!=381 or coding[:3]!='ATG'):
        raise ValueError('Complete canonical DUSP6 protein encoding disagrees')
    counts=Counter(sequence.replace('T','U')); aa=Counter(encoded)
    if {key:aa[key] for key in 'ACDEFGHIKLMNPQRSTVWY'}!=protein['composition']['standard_amino_acid_counts']:
        raise ValueError('Protein composition disagrees with MANE')
    receipt_path=Path('artifacts/dusp6_reference_v1/receipt.json')
    receipt=json.loads(receipt_path.read_text())
    if receipt['sha256']!=PINS['artifacts/dusp6_reference_v1/NM_001946.4.gb'] or receipt['bytes']>64*1024:
        raise ValueError('Bounded official acquisition receipt changed')
    snapshots={**PINS,str(receipt_path):digest(receipt_path),str(Path(__file__).resolve()):digest(__file__)}
    if any(digest(path)!=sha for path,sha in snapshots.items()):raise ValueError('Read-only reference input changed')
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'contract':'DUSP6_MANE_reference_body_ORF_v1',
        'MANE_pair':row,'acquisition_receipt':receipt,'input_sha256':snapshots,
        'RNA':{'reference':'NM_001946.4','alias':'ENST00000279488.8','length':len(sequence),
            'DNA_alphabet_sha256':dna_sha,'RNA_U_sha256':rna_sha,'base_counts':{key:counts[key] for key in 'ACGU'},
            'terminal_A_run_length':len(sequence)-len(sequence.rstrip('A')),'polyA_tail_inferred':False},
        'protein':{'reference':'NP_001937.2','alias':'ENSP00000279488.6','length':len(encoded),
            'sequence_sha256':encoded_sha,'amino_acid_counts':{key:aa[key] for key in 'ACDEFGHIKLMNPQRSTVWY'},
            'cost_basis':'Gross reference ORF incorporation including first Met; no processing/recycling credit.'},
        'encoding':{'annotated_CDS_including_stop':[start,end],'coding_body':[start,end-3],
            'start_codon_RNA':coding[:3].replace('T','U'),'terminal_stop_codon_RNA':coding[-3:].replace('T','U'),
            'complete_table1_translation_equals_GenBank_annotation_and_MANE_protein':True,
            'GenBank_RNA_body_equals_MANE_reference':True,'transl_except_annotations':reference['transl_except_annotations']},
        'native_source_gene':'DUSP6','native_protein_alias':'MKP3','source_cell_isoform_resolved':False,
        'cell_expression_or_maturation_inferred':False,'native_models_protocols_and_accepted_outputs_modified':False,
        'new_source_bytes':receipt['bytes'],'experimental_target_data_acquired':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as handle:handle.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'RNA':report['RNA'],'protein':report['protein'],
                     'encoding':report['encoding']},indent=2))


if __name__=='__main__':main()
