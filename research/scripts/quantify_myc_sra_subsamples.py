"""Requantify stratified original McLean fragments at transcript level against GENCODE v24."""
import argparse
import csv
import gzip
from hashlib import sha256
from math import isfinite
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from sample_myc_sra_blocks import intervals
from score_dusp6_gse282654 import SAMPLES
from score_myc_late_rna import MYC,REFS
from score_flat90_transfer import RESULTS,read_json,require,save,sha

REFERENCE='3ddc100f9a50f612fd2be51c91f3be29183b89c5ee5a15539755ff87d99e4835'


def held_transcripts(stream,expected,gene):
    reader=csv.DictReader(stream,delimiter='\t')
    require(reader.fieldnames==['target_id','length','eff_length','est_counts','tpm'],'Quantifier header mismatch')
    counts={};tpms={};effective={};total=0.
    for row in reader:
        tags=row['target_id'].split('|')
        if tags[0] not in expected and tags[1]!=gene:
            continue
        require(tags[0] in expected and tags[1]==gene and tags[5]=='MYC' and tags[0] not in counts,'MYC transcript identity conflict')
        tx=tags[0]
        counts[tx]=float(row['est_counts']);tpms[tx]=float(row['tpm']);effective[tx]=float(row['eff_length'])
        require(all(isfinite(v) and v>=0 for v in (counts[tx],tpms[tx],effective[tx])),'Invalid transcript estimate')
        total+=tpms[tx]
    require(set(counts)==expected,'Missing MYC transcript estimate')
    return dict(MYC_tpm=tpms,MYC_estimated_fragments=counts,MYC_effective_length=effective,gene_summed_TPM=total)


def quantify(root,gsm,kind,index_identity):
    records=[read_json(root/'sampled'/gsm/f'block{i}.json') for i in range(1,9)]
    first=records[0]['identity']
    spans=intervals(first['total_source_spots'],8,250000)
    stats=ET.parse(root/(gsm+'-spots.xml')).getroot()
    require(int(stats.get('spot_count'))==first['total_source_spots'] and stats.get('accession')==first['url'],'VDB and ENA source counts differ')
    for r,(a,b) in zip(records,spans,strict=True):
        require(r['identity']['first']==a and r['identity']['last']==b and r['identity']['etag']==first['etag'] and
                r['identity']['GSM']==gsm and r['identity']['source_bytes']==first['source_bytes'],'Acquisition or physical sample mismatch')
    folder=root/'quant'/gsm/kind;folder.mkdir(parents=True,exist_ok=True)
    selected=records if kind in ('pooled','pooled_RF') else [records[int(kind.removeprefix('block'))-1]]
    paths=[root/'sampled'/gsm/filename for r in selected for filename in sorted(r['files'])]
    require(all(sha(root/'sampled'/gsm/f)==h for r in selected for f,h in r['files'].items()),'Read-pair artifact changed')
    marker=folder/'audit.json.gz'
    lock=dict(index_sha256=index_identity['index_sha256'],kallisto_sha256=index_identity['quantifier_sha256'],
              selected_sha256=[sha(p) for p in paths],kind=kind,script_sha256=sha(Path(__file__)))
    if marker.exists():
        existing=read_json(marker);require(existing['inputs']==lock,'Prior RNA run inputs differ');return existing
    args=[str(root/'kallisto/kallisto'),'quant','-i',str(root/'gencode.v24.idx'),'-t','3','--plaintext','-o',str(folder)]
    if kind=='pooled_RF':
        args.append('--rf-stranded')
    with (folder/'quant.log').open('wb') as log:
        subprocess.run([*args,*map(str,paths)],stdout=log,stderr=log,check=True)
    qc=read_json(folder/'run_info.json')
    require(qc['n_processed']==len(selected)*250000 and 0<qc['n_pseudoaligned']<=qc['n_processed'],'Quantifier fragments do not match sampling')
    abundances=folder/'abundance.tsv'
    with abundances.open() as src:
        out=held_transcripts(src,set(REFS),MYC)
    # Preserve the full quantification output once in compressed form for subsequent identity checks.
    packed=folder/'abundance.tsv.gz'
    with abundances.open('rb') as source,gzip.open(packed,'wb',compresslevel=2) as dest:
        for block in iter(lambda:source.read(1<<20),b''):
            dest.write(block)
    out.update(inputs=lock,run_info=qc,abundance_sha256=sha(abundances),gzip_sha256=sha(packed),GSM=gsm,accession=first['accession'])
    checksum=sha256()
    with gzip.open(packed,'rb') as verified:
        for block in iter(lambda:verified.read(1<<20),b''):
            checksum.update(block)
    require(checksum.hexdigest()==out['abundance_sha256'],'Compressed abundance readback differs')
    abundances.unlink()
    save(marker,out)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('--kind',required=True,choices=['pooled','pooled_RF','blocks'])
    args=parser.parse_args();root=args.source
    require(sha(root/'gencode.v24.transcripts.fa.gz')==REFERENCE,'Reference digest mismatch')
    identity=dict(reference_sha256=REFERENCE,index_sha256=sha(root/'gencode.v24.idx'),quantifier_sha256=sha(root/'kallisto/kallisto'))
    kinds=['block'+str(n) for n in range(1,9)] if args.kind=='blocks' else [args.kind]
    out={}
    for sample in SAMPLES:
        gsm=sample['GSM']
        samples={k:quantify(root,gsm,k,identity) for k in kinds};out[gsm]=samples if args.kind=='blocks' else samples[kinds[0]]
        print(gsm,args.kind,flush=True)
    save(RESULTS/f'myc_mclean_v24_{args.kind}.json.gz',dict(samples=out,reference=identity,group_membership=SAMPLES,
                                                           depths='eight disjoint blocks of 250,000 paired spots per biological library',
                                                           preprocessing='raw paired fragments passed to Kallisto 0.46.2; RF only in explicit sensitivity',
                                                           software_sha256=sha(Path(__file__))))
