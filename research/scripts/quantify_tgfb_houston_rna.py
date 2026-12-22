"""Reconstruct stratified Houston pseudobulks from deposited technical and cDNA reads."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from xml.etree import ElementTree
import zipfile

from sample_myc_sra_blocks import intervals
from score_flat90_transfer import require, sha

# The first three sequence reads in each original spot are index, barcode/UMI and cDNA.
LIBRARIES = {
    'SRR13606307': (0, 2, 'MCF10A_0d'), 'SRR13606305': (1, 2, 'MCF10A_1d'),
    'SRR13606304': (2, 2, 'MCF10A_2d'), 'SRR13606303': (3, 2, 'MCF10A_3d'),
    'SRR13606306': (0, 1, 'MCF10A_0Bd'), 'SRR13606302': (4, 1, 'MCF10A_4d'),
    'SRR13606301': (8, 1, 'MCF10A_8d'),
}
INDEX_SHA = 'be429c7beb254301ac434a2c827cfeb644612ee6c3a02cb245e407c53cc026df'


def split_spots(stream, destinations, accession, first, last):
    """Enforce physical spot order before separating the two input FASTQs for Kallisto."""
    prefix = b'@' + accession.encode() + b'.'
    for spot in range(first, last + 1):
        spot_id = prefix + str(spot).encode()
        for read in (1, 2, 3):
            header, sequence, separator, quality = (stream.readline() for _ in range(4))
            require(header.rstrip() == spot_id + b'/' + str(read).encode() and separator.rstrip() == b'+' and
                    len(sequence) == len(quality) and len(sequence.rstrip()) > 0, 'Missing or reordered SRA read')
            if read == 2:
                require(len(sequence.rstrip()) >= 26, 'Truncated 10x barcode read')
            if read == 3:
                require(len(sequence.rstrip()) >= 31, 'Truncated cDNA read')
            if read > 1:
                destinations[read-2].writelines((header, sequence, separator, quality))
    require(not stream.read(1), 'Extra physical spots in interval')


def capture(root, accession, block, depth):
    require(sha(root/'design.tsv')=='9e98463ee331adca9c2399b0e1d59e7e26e618abe792f9b410c27960c35c7710',
            'Changed ENA run and sample records')
    design = list(csv.DictReader((root/'design.tsv').read_text().splitlines(), delimiter='\t'))
    rows = [r for r in design if r['run_accession'] == accession]
    require(len(rows) == 1 and rows[0]['sample_alias'] == LIBRARIES[accession][2], 'Library alias mismatch')
    first, last = intervals(int(rows[0]['read_count']), 4, depth)[block-1]
    tool = next(root.glob('sratoolkit.*/bin/fastq-dump'))
    url = f'https://sra-pub-run-odp.s3.amazonaws.com/sra/{accession}/{accession}'
    library = root/accession if depth == 250000 else root/"deep"/accession
    folder = library/str(block)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder/n for n in ('barcode.fq.gz','cdna.fq.gz')]
    pending = [p.with_suffix('.partial') for p in paths]
    receipt = folder/'capture.json'
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        require(previous['sha256'] == [sha(p) for p in paths] and
                (previous['first'], previous['last']) == (first, last), 'Changed sampled block')
        return
    command = [str(tool),'--split-spot','--stdout','--defline-seq','@$ac.$si/$ri','--defline-qual','+',
               '-N',str(first),'-X',str(last),url]
    with (folder/'capture.log').open('wb') as logfile, subprocess.Popen(command,stdout=subprocess.PIPE,stderr=logfile) as proc:
        try:
            with gzip.open(pending[0],'wb',compresslevel=1) as barcode, gzip.open(pending[1],'wb',compresslevel=1) as cdna:
                split_spots(proc.stdout,(barcode,cdna),accession,first,last)
        finally:
            proc.stdout.close()
        require(proc.wait() == 0,'SRA block extraction failed')
    for stage,path in zip(pending,paths):
        stage.replace(path)
    receipt.write_text(json.dumps(dict(url=url,accession=accession,first=first,last=last,
                                       sha256=[sha(p) for p in paths],design_sha256=sha(root/'design.tsv')))+'\n')


def author_barcodes(path, day, batch):
    require(sha(path) == '62c15ec972589e08482eb10e84f1d250a5116c99906d1dccc8c856abce5327a3','Changed author cell identities')
    with zipfile.ZipFile(path) as z:
        strings = [''.join(v.itertext()) for v in ElementTree.fromstring(z.read('xl/sharedStrings.xml'))]
        rows = ElementTree.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')
    codes = set()
    for row in rows[1:]:
        fields = {cell.get('r').rstrip('0123456789'):strings[int(cell.findtext('{*}v'))]
                  for cell in row.findall('{*}c') if cell.get('t') == 's'}
        if fields['B'] == f'MCF10A_t{day}' and fields['F'] == f'Batch{batch}':
            prefix = fields['B']+'_'
            seq = fields['A'].removeprefix(prefix)
            require(fields['A'].startswith(prefix) and len(seq)==16 and set(seq)<=set('ACGT'),
                    'Invalid author cell barcode')
            require(seq not in codes and fields['I']==('N' if batch==1 and day==0 else 'Y'), 'Ambiguous author inclusion')
            codes.add(seq)
    require(codes, 'Missing author barcodes')
    return codes


def clean_barcodes(inputs, outputs, barcodes, umi):
    """Check the original bases before Kallisto packs barcodes and UMIs into two-bit integers."""
    sequences={b.encode() for b in barcodes}
    kept=0
    with gzip.open(inputs[0],'rb') as source_bc, gzip.open(inputs[1],'rb') as source_cdna, \
            gzip.open(outputs[0],'wb',compresslevel=1) as dest_bc, gzip.open(outputs[1],'wb',compresslevel=1) as dest_cdna:
        while header:=source_bc.readline():
            bc=[header,source_bc.readline(),source_bc.readline(),source_bc.readline()]
            cdna=[source_cdna.readline() for _ in range(4)]
            require(bc[0].split(b'/')[0]==cdna[0].split(b'/')[0] and bc[0].endswith(b'/2\n') and cdna[0].endswith(b'/3\n'),
                    'Mismatch between technical barcode and cDNA spot')
            bases=bc[1].rstrip()
            if bases[:16] in sequences and len(bases)>=16+umi and set(bases[16:16+umi])<=set(b'ACGT'):
                kept+=1
                dest_bc.writelines(bc)
                dest_cdna.writelines(cdna)
        require(not source_cdna.read(1), 'Excess cDNA spots')
    return kept


def collect_bus(stream, equivalence_genes, barcodes, umi_length):
    """Accept only exact published cells and reads assignable to exactly one Ensembl gene."""
    require(stream.read(4) == b'BUS\0', 'Invalid BUS magic')
    version, bc, umi, description = struct.unpack('<IIII',stream.read(16))
    require((version,bc,umi)==(1,16,umi_length), 'Changed BUS chemistry')
    stream.read(description)
    reads = Counter()
    molecules = set()
    qc = Counter()
    for record in iter(lambda:stream.read(32), b''):
        barcode, umi, group, count, _, _ = struct.unpack('<QQiIII',record)
        require(0<=group<len(equivalence_genes) and count==1, 'Invalid unsorted BUS record')
        qc['mapped_records'] += 1
        if barcode in barcodes:
            qc['barcode_matched'] += 1
            gene = equivalence_genes[group]
            if gene is not None:
                reads[gene] += 1
                molecules.add((gene,barcode,umi))
                qc['assigned_reads'] += 1
    return reads,molecules,qc


def quantify(root, accession, depth):
    day,batch,_ = LIBRARIES[accession]
    umi = 10 if batch==1 else 12
    barcodes = author_barcodes(root/'sd01.xlsx',day,batch)
    library = root/accession if depth == 250000 else root/"deep"/accession
    # Separate pseudoalignments preserve physical block membership for omission analyses.
    codes={int(''.join(str('ACGT'.index(base)) for base in seq),4) for seq in barcodes}
    read_blocks, molecule_blocks, audits = [], [], []
    for block in range(1,5):
        folder = library/str(block)
        output = folder/'bus'
        receipt = json.loads((folder/'capture.json').read_text())
        inputs = [folder/'barcode.fq.gz',folder/'cdna.fq.gz']
        require([sha(p) for p in inputs]==receipt['sha256'], 'Changed physical FASTQ')
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            filtered=[Path(staging)/p.name for p in inputs]
            retained=clean_barcodes(inputs,filtered,barcodes,umi)
            command = [str(root/'kallisto/kallisto'),'bus','-i',str(root/'gencode.v24.idx'),'-o',str(output),
                       '-x',f'0,0,16:0,16,{16+umi}:1,0,0','-t','1',*map(str,filtered)]
            with (folder/'bus.log').open('wb') as log:
                subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        transcripts=[line.split('|')[1].split('.')[0] for line in (output/'transcripts.txt').read_text().splitlines()]
        groups=[]
        for line in (output/'matrix.ec').read_text().splitlines():
            index,members=line.split()
            require(int(index)==len(groups), 'Non-contiguous equivalence class')
            genes={transcripts[int(i)] for i in members.split(',')}
            groups.append(genes.pop() if len(genes)==1 else None)
        with (output/'output.bus').open('rb') as stream:
            reads, molecules, qc = collect_bus(stream,groups,codes,umi)
        require(qc['mapped_records']==qc['barcode_matched']<=retained,'BUS barcode differs from original sequence')
        qc['author_barcoded_cdna']=retained
        read_blocks.append(reads)
        molecule_blocks.append(molecules)
        audits.append(dict(capture=receipt,qc=qc,bus_sha256=sha(output/'output.bus')))
    # Rebuild the molecule union after each omission so cross-block duplicates
    # only count once in the full and leave-one-out pseudobulks.
    counts={}
    for omitted in (-1,0,1,2,3):
        kept=[i for i in range(4) if i!=omitted]
        read_counts=sum((read_blocks[i] for i in kept),Counter())
        molecules=set.union(*(molecule_blocks[i] for i in kept))
        counts[str(omitted)]=dict(reads=dict(read_counts),umi=dict(Counter(g for g,_,_ in molecules)))
    payload=dict(accession=accession,day=day,batch=batch,author_barcodes=len(barcodes),umi_length=umi,
                 audits=audits,counts=counts,reference_sha256=INDEX_SHA,spots_per_block=depth)
    # The same library can be safely regenerated on another Linux host.
    packed=gzip.compress(json.dumps(payload,sort_keys=True,separators=(',',':')).encode(),mtime=0)
    stage=library/'quantification.json.gz.partial'
    stage.write_bytes(packed)
    stage.replace(library/'quantification.json.gz')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('accession',choices=LIBRARIES)
    cli.add_argument('--depth',type=int,default=250000,choices=(250000,1000000))
    cli.add_argument('--block',type=int,choices=range(1,5))
    args=cli.parse_args()
    if args.block:
        capture(args.source.resolve(),args.accession,args.block,args.depth)
    else:
        require(sha(args.source/'gencode.v24.idx')==INDEX_SHA,'Changed whole-transcriptome index')
        quantify(args.source.resolve(),args.accession,args.depth)
