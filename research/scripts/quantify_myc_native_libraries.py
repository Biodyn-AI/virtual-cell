"""Quantify complete native SRA objects against the same v24 reference as the original-read blocks."""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from quantify_gupta_full_libraries import source_integrity
from quantify_myc_sra_subsamples import held_transcripts
from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_myc_late_rna import MYC, REFS
from stream_gupta_libraries import pipe_pairs


def validate_physical_run(identity,sample,ena):
    spots=int(ena['read_count'])
    require(identity['GSM']==sample['GSM'] and identity['experiment']==sample['SRX']==ena['experiment_accession']
            and identity['accession']==ena['run_accession'] and ena['library_layout']=='PAIRED'
            and spots==identity['total_source_spots'] and spots>0,'Inconsistent physical paired-read specimen')
    return spots


def quantify(root,sample,extractor):
    reference=read_json(RESULTS/'myc_mclean_v24_pooled.json.gz')['reference']
    index=root/'gencode.v24.idx';kallisto=root/'kallisto/kallisto';gsm=sample['GSM']
    identity=read_json(root/'sampled'/gsm/'block1.json')['identity']
    with (root/'ena-all.tsv').open() as archive:
        ena,=[r for r in csv.DictReader(archive,delimiter='\t') if r['experiment_accession']==sample['SRX']]
    spots=validate_physical_run(identity,sample,ena);accession=identity['accession']
    require(sha(index)==reference['index_sha256'] and sha(kallisto)==reference['quantifier_sha256']
            and sha(extractor)==identity['tool_sha256'],'Reference, quantifier or extractor changed')
    folder=root/'native-quant'/gsm;folder.mkdir(parents=True,exist_ok=True)
    source=root/'sra-stage'/(accession+'.sra')
    verified=source_integrity(source,{'bytes':identity['source_bytes'],'etag':identity['etag'].strip('"')})
    require(verified==read_json(source.with_name(accession+'-verified.json')),'Staged source changed')
    marker=folder/'verified.json.gz';packed=folder/'abundance.tsv.gz'
    if marker.exists():
        receipt=read_json(marker)
        require(receipt['original']==verified and receipt['abundance_gz_sha256']==sha(packed),'Saved library changed')
        return receipt
    with TemporaryDirectory(dir=folder) as scratch, (folder/'extraction.log').open('wb') as log:
        command=[kallisto,'quant','-i',index,'-t','3','--plaintext','-o',folder]
        # Reuse the Carrera two-FIFO reader, which validates both names and every spot in order.
        with subprocess.Popen([extractor,'--split-spot','--stdout','--skip-technical','--defline-seq',
                               '@'+accession+'.$si/$ri','--defline-qual','+',source],
                              stdout=subprocess.PIPE,stderr=log,cwd=scratch) as reads:
            try:
                count=pipe_pairs(reads.stdout,accession,Path(scratch),command)
            finally:
                reads.stdout.close()
            require(reads.wait()==0,'Native read extraction failed')
    qc=read_json(folder/'run_info.json')
    require(count==qc['n_processed']==spots and 0<qc['n_pseudoaligned']<=spots,'Native read accounting failed')
    table=folder/'abundance.tsv'
    with table.open() as stream:
        metrics=held_transcripts(stream,set(REFS),MYC)
    with table.open('rb') as src,gzip.open(packed,'wb',compresslevel=6) as dst:
        shutil.copyfileobj(src,dst)
    digest=sha256()
    with gzip.open(packed,'rb') as src:
        for chunk in iter(lambda:src.read(1<<20),b''):
            digest.update(chunk)
    require(digest.hexdigest()==sha(table),'Stored abundance table changed on readback')
    receipt=dict(**metrics,GSM=gsm,accession=accession,run_info=qc,original=verified,archive=identity,
                 source_table_sha256=sha(root/'ena-all.tsv'),reference=reference,extractor_sha256=sha(extractor),
                 abundance_sha256=digest.hexdigest(),abundance_gz_sha256=sha(packed),script_sha256=sha(Path(__file__)))
    save(marker,receipt)
    return receipt


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path)
    cli.add_argument('--gsm',choices=[s['GSM'] for s in SAMPLES]);cli.add_argument('--fastq-dump',type=Path)
    args=cli.parse_args()
    if args.gsm:
        require(args.fastq_dump is not None,'Select the registered original reads extractor')
        sample,=[s for s in SAMPLES if s['GSM']==args.gsm]
        receipt=quantify(args.root,sample,args.fastq_dump)
        print(args.gsm,receipt['run_info']['n_processed'],receipt['run_info']['n_pseudoaligned'],flush=True)
    else:
        samples={s['GSM']:read_json(args.root/'native-quant'/s['GSM']/'verified.json.gz') for s in SAMPLES}
        for gsm,r in samples.items():
            require(r['GSM']==gsm and r['abundance_gz_sha256']==sha(args.root/'native-quant'/gsm/'abundance.tsv.gz'),
                    'Invalid complete library readback')
        save(RESULTS/'myc_mclean_v24_native_complete.json.gz',dict(samples=samples,group_membership=SAMPLES,
             reference=read_json(RESULTS/'myc_mclean_v24_pooled.json.gz')['reference']))
