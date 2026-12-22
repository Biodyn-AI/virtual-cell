"""Count all early Houston cDNAs and exactly deduplicate gene/cell/UMI across SRA intervals."""
import argparse
from collections import Counter
import gzip
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from quantify_tgfb_houston_rna import LIBRARIES, INDEX_SHA, author_barcodes
from score_flat90_transfer import require, sha

BUS_DTYPE=np.dtype([('barcode','<u8'),('umi','<u8'),('ec','<i4'),('count','<u4'),('flags','<u4'),('pad','<u4')])
# Scientific identities are independent of the order in which a worker sees genes or barcodes.
# The fixed layout packs up to 24 UMI bits, 12 cell bits, and an Ensembl gene index into uint64.
GENE_SHIFT=np.uint64(36)


def assigned_keys(barcode,umi,ec,sorted_cells,ec_genes):
    cell=np.searchsorted(sorted_cells,barcode)
    require(len(sorted_cells)<4096 and np.all(cell<len(sorted_cells)) and np.array_equal(sorted_cells[cell],barcode),
            'BUS cell disagrees with published barcode')
    require(np.all(umi<(1<<24)) and np.all((ec>=0)&(ec<len(ec_genes))), 'Invalid UMI or equivalence identifier')
    gene=ec_genes[ec]
    valid=gene>=0
    return (gene[valid].astype(np.uint64)<<GENE_SHIFT)|(cell[valid].astype(np.uint64)<<np.uint64(24))|umi[valid]


def molecule_counts_by_omission(fractions,n_genes):
    keys=np.unique(np.concatenate(fractions))
    # A molecule observed in two quarters survives either single omission.
    # Record quarter membership once instead of making four enormous sorted unions.
    present=np.zeros(len(keys),dtype=np.uint8)
    for quarter,part in enumerate(fractions):
        present[np.searchsorted(keys,part)] |= np.uint8(1<<quarter)
    gene=(keys>>GENE_SHIFT).astype(np.int32)
    whole=np.bincount(gene,minlength=n_genes)
    counts={-1:whole}
    for quarter in range(len(fractions)):
        lost=np.bincount(gene[present==(1<<quarter)],minlength=n_genes)
        counts[quarter]=whole-lost
    return counts


def mapped_keys(bus_dir,cells,genes):
    transcripts=[line.split('|')[1].split('.')[0] for line in (bus_dir/'transcripts.txt').read_text().splitlines()]
    group=[]
    with (bus_dir/'matrix.ec').open() as stream:
        for line in stream:
            idx,members=line.split()
            require(int(idx)==len(group),'Invalid equivalence class')
            ids={transcripts[int(i)] for i in members.split(',')}
            group.append(genes[ids.pop()] if len(ids)==1 else -1)
    with (bus_dir/'output.bus').open('rb') as stream:
        require(stream.read(4)==b'BUS\0','Invalid BUS file')
        version,bc,umi,desc=np.fromfile(stream,dtype='<u4',count=4)
        require((version,bc,umi)==(1,16,12),'Invalid v3 BUS schema')
        stream.read(int(desc))
        records=np.fromfile(stream,dtype=BUS_DTYPE)
    require(np.all(records['count']==1),'Unexpected collapsed BUS count')
    mapped=assigned_keys(records['barcode'],records['umi'],records['ec'],cells,np.asarray(group,dtype=np.int32))
    return len(records),mapped


def extract_fasta(root,source,folder,first,last,barcode_strings,read_lengths):
    # The original SRA has index, barcode/UMI, cDNA. Kallisto does not use Phred scores.
    # Bounded FASTA pairs avoid storing several complete uncompressed FASTQ libraries.
    tool=next(root.glob('sratoolkit.*/bin/vdb-dump'))
    cmd=[str(tool),'-f','tab','-I','-C','READ','-T','SEQUENCE','-R',f'{first}-{last}',str(source)]
    observed=set()
    retained=0
    next_spot=first
    width=sum(read_lengths)
    with (folder/'barcode.fa').open('wb') as bc,(folder/'cdna.fa').open('wb') as cdna, \
            (folder/'vdb.log').open('wb') as log,subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log) as proc:
        for row in proc.stdout:
            identity,sequence=row.rstrip(b'\n').split(b'\t')
            require(int(identity)==next_spot and len(sequence)==width,'Unexpected SRA spot or read length')
            next_spot+=1
            barcode=sequence[8:24]
            if barcode in barcode_strings and not sequence[24:36].translate(None,b'ACGT'):
                retained+=1
                observed.add(barcode)
                # A shared name preserves physical mate identity without duplicating long accession strings.
                header=b'>'+identity+b'\n'
                bc.write(header+sequence[8:36]+b'\n')
                cdna.write(header+sequence[36:]+b'\n')
        require(proc.wait()==0 and next_spot==last+1,'Incomplete SRA extraction')
    return retained,observed


def batch(root,source,folder,first,last,barcode_strings,codes,genes,lens):
    folder.mkdir(exist_ok=True,parents=True)
    # A second worker can finish a different physical quarter while the primary
    # process streams earlier intervals. Competing readers share completed receipts.
    with (folder/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return quantify_interval(root,source,folder,first,last,barcode_strings,codes,genes,lens)


def quantify_interval(root,source,folder,first,last,barcode_strings,codes,genes,lens):
    if (folder/'receipt.json').is_file():
        saved=json.loads((folder/'receipt.json').read_bytes())
        require((saved['first'],saved['last'])==(first,last) and (folder/'keys.npy').is_file()
                and (folder/'reads.npy').is_file(), 'Incomplete cached full interval')
        return saved
    started=time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        work=Path(scratch)
        retained,observed=extract_fasta(root,source,work,first,last,barcode_strings,lens)
        extraction=time.monotonic()-started
        out=work/'bus'
        command=[str(root/'kallisto/kallisto'),'bus','-t','2','-i',str(root/'gencode.v24.idx'),
                 '-o',str(out),'-x','0,0,16:0,16,28:1,0,0',str(work/'barcode.fa'),str(work/'cdna.fa')]
        with (folder/'kallisto.log').open('wb') as log:
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        mapped,keys=mapped_keys(out,codes,genes)
        require(mapped<=retained and len(keys)<=mapped,'Invalid alignment counts')
        reads=np.bincount((keys>>GENE_SHIFT).astype(np.int64),minlength=len(genes))
        np.save(folder/'reads.npy',reads)
        np.save(folder/'keys.npy',np.unique(keys))
    receipt=dict(first=first,last=last,spots=last-first+1,author_cdna=retained,mapped=mapped,assigned=len(keys),
                 observed_cells=sorted(v.decode() for v in observed),extract_seconds=extraction,seconds=time.monotonic()-started)
    stage=folder/'receipt.json.partial'
    stage.write_text(json.dumps(receipt))
    stage.replace(folder/'receipt.json')
    return receipt


def run(root,accession,pilot,only_quarter):
    day,batch_id,_=LIBRARIES[accession]
    require(batch_id==2,'Only the author-retained v3 study is registered for full depth')
    source=root/'full-source'/(accession+'.sra')
    meta=json.loads((root/'all-sra-sources.json').read_bytes())[accession]['files'][0]
    # Read from a local, publisher-verified SRA. The toolkit can materialize a hidden
    # temporary cache outside the study scratch directory for URL inputs.
    with source.open('rb') as stream:
        require(source.stat().st_size==meta['size'] and hashlib.file_digest(stream,'md5').hexdigest()==meta['md5'],
                'Incomplete or altered SRA source')
    require(sha(root/'gencode.v24.idx')==INDEX_SHA, 'Changed whole-transcriptome index')
    vdb=next(root.glob('sratoolkit.*/bin/vdb-dump'))
    lens=list(map(int,subprocess.check_output([str(vdb),'-f','tab','-C','READ_LEN','-R','1',str(source)],text=True).strip().split(',')))
    require(lens[:2]==[8,28] and len(lens)==3 and lens[2]>=31,'Unexpected SRA read layout')
    codestr=author_barcodes(root/'sd01.xlsx',day,2)
    codes=np.array(sorted(int(''.join(str('ACGT'.index(b)) for b in seq),4) for seq in codestr),dtype=np.uint64)
    codebytes={s.encode() for s in codestr}
    with gzip.open(root/'gencode.v24.transcripts.fa.gz','rt') as transcriptome:
        symbols=sorted({line.split('|')[1].split('.')[0] for line in transcriptome if line.startswith('>')})
    genes={gene:i for i,gene in enumerate(symbols)}
    if pilot:
        ref=json.loads((root/accession/'1/capture.json').read_bytes())
        folder=root/'pilot'/accession
        info=batch(root,source,folder,ref['first'],ref['last'],codebytes,codes,genes,lens)
        expected=json.loads(gzip.decompress((root/accession/'quantification.json.gz').read_bytes()))
        # A block's raw reads are exactly recovered by subtracting its omitted pool from the full pool.
        target=Counter(expected['counts']['-1']['reads'])
        target.subtract(expected['counts']['0']['reads'])
        reads=np.load(folder/'reads.npy')
        require({gene:int(n) for gene,n in zip(symbols,reads) if n}==+target,'Full processor failed read replay')
        # Verify identity of every unique molecular tuple, including cross-gene and same-cell duplicates.
        from quantify_tgfb_houston_rna import collect_bus
        old=root/accession/'1'/'bus'
        transcripts=[v.split('|')[1].split('.')[0] for v in (old/'transcripts.txt').read_text().splitlines()]
        groups=[]
        for row in (old/'matrix.ec').read_text().splitlines():
            available={transcripts[int(i)] for i in row.split()[1].split(',')}
            groups.append(available.pop() if len(available)==1 else None)
        with (old/'output.bus').open('rb') as stream:
            _,molecules,_=collect_bus(stream,groups,set(map(int,codes)),12)
        positions={int(v):i for i,v in enumerate(codes)}
        keys=np.array(sorted((genes[g]<<36)|(positions[c]<<24)|u for g,c,u in molecules),dtype=np.uint64)
        require(np.array_equal(keys,np.load(folder/'keys.npy')),'Full processor failed molecule replay')
        print(json.dumps({k:v for k,v in info.items() if k!='observed_cells'}|{'exact_molecular_replay':len(keys)}),flush=True)
        return
    import csv
    with (root/'design.tsv').open() as design:
        n=int(next(r for r in csv.DictReader(design,delimiter='\t') if r['run_accession']==accession)['read_count'])
    library=root/'full'/accession
    quarter_lists=[]
    quarter_reads=[]
    audits=[]
    coverage=[]
    for quarter in range(4):
        if only_quarter is not None and quarter!=only_quarter:
            continue
        first=1+quarter*n//4
        end=(quarter+1)*n//4
        output=library/str(quarter)
        parts=[]
        for begin in range(first,end+1,5000000):
            last=min(end,begin+4999999)
            part=output/f'{begin}-{last}'
            record=batch(root,source,part,begin,last,codebytes,codes,genes,lens)
            parts.append((part,record))
        if only_quarter is not None:
            print(accession,'prepared quarter',quarter+1,flush=True)
            return
        distinct=np.unique(np.concatenate([np.load(part/'keys.npy') for part,_ in parts]))
        quarter_lists.append(distinct)
        quarter_reads.append(np.sum([np.load(part/'reads.npy') for part,_ in parts],axis=0))
        seen=set.union(*(set(record['observed_cells']) for _,record in parts))
        coverage.append(seen)
        audits.append(dict(first=first,last=end,spots=end-first+1,segments=[
            {k:v for k,v in record.items() if k!='observed_cells'} for _,record in parts]))
        print(accession,'completed quarter',quarter+1,flush=True)
    counts={}
    molecule_counts=molecule_counts_by_omission(quarter_lists,len(genes))
    for omitted in (-1,0,1,2,3):
        selected=[i for i in range(4) if i!=omitted]
        reads=np.sum([quarter_reads[i] for i in selected],axis=0)
        umis=molecule_counts[omitted]
        counts[str(omitted)]={kind:{g:int(v) for g,v in zip(symbols,array) if v}
                              for kind,array in [('reads',reads),('umi',umis)]}
    payload=dict(accession=accession,day=day,batch=batch_id,author_barcodes=len(codes),umi_length=12,
                 source_spots=n,source_bytes=meta['size'],source_md5=meta['md5'],audits=audits,counts=counts,
                 reference_sha256=INDEX_SHA,barcode_coverage=dict(per_block=[len(v) for v in coverage],
                    union=len(set.union(*coverage)),all_blocks=len(set.intersection(*coverage))))
    pending=library/'quantification.json.gz.partial'
    pending.write_bytes(gzip.compress(json.dumps(payload,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    pending.replace(library/'quantification.json.gz')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('run',choices=LIBRARIES)
    cli.add_argument('--pilot',action='store_true')
    cli.add_argument('--only-quarter',type=int,choices=range(4))
    args=cli.parse_args()
    run(args.source.resolve(),args.run,args.pilot,args.only_quarter)
