"""Count time-resolved nuclear measurements on a common coding axis in hg19."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd

from scripts.systems_promoters_issue import digest, REPO, resources

PLAN = '2f2c508e02023b876628e47b8ddb73abe2951dfc5c08fd28dfc3cc63b242d200'
CATALOG = '40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea'
AXIS = '28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'
REF = '28e7fe22cf1923a6887c7b60e6004c75987f810b8374d4d396021a34ac0410d1'
PREVIOUS = {'registration':'9d4ca9fbe2d378779d4b1e1d513186b21b63909ba50b7c7be8defb69d0aaa7eb',
            'score':'ebc46004b363a995db82b5072461e4f528935795ca9b6630e43bd9e50557868b'}
CHROMS = {'chr'+str(c) for c in (*range(1,23),'X','Y')}
POL = ('promoter','early_body','full_body','distal')
MARK = ('acetyl',)


def synonyms(pairs,genes):
    accepted = set(genes)
    rows = list(pairs)
    current = {name for name,_ in rows}
    previous = defaultdict(set)
    for name,past in rows:
        for old in past.split('|'):
            if old and old not in current:
                previous[old].add(name)
    lookup = {name:name for name in current&accepted}
    for old,names in previous.items():
        if len(names)==1 and names<=accepted:
            lookup[old] = next(iter(names))
    return lookup


def pieces(left,right,gaps):
    start = max(left,0)
    for a,b in sorted(gaps):
        if a>=right:
            break
        if b<=start:
            continue
        if a>start:
            yield start,a
        start = max(start,b)
    if start<right:
        yield start,right


def windows(lines,lookup,expected):
    records,spans = defaultdict(list),defaultdict(set)
    for row in lines:
        acc,chrom,strand = row[1:4]
        if chrom not in CHROMS:
            continue
        start,end,cds0,cds1 = map(int,row[4:8])
        gene = lookup.get(row[12])
        spans[chrom].add((start,end,gene or ''))
        if not gene or not acc.startswith('NM_') or cds0>=cds1:
            continue
        a,b = [list(map(int,s.strip(',').split(','))) for s in row[9:11]]
        if not len(a)==len(b)==int(row[8]) or strand not in ('+','-'):
            raise ValueError('Malformed coding record')
        coding = sum(max(0,min(y,cds1)-max(x,cds0)) for x,y in zip(a,b))
        records[gene].append((chrom,strand,start,end,acc,coding))
    by_chrom = defaultdict(list)
    for gene,rows in records.items():
        chrom,strand,start,end,ac,_ = min(rows,key=lambda x:(-x[5],x[2]-x[3],x[4]))
        if (chrom!='chr'+expected[gene] or any(r[:2]!=(chrom,strand) or r[3]<=start or r[2]>=end
                                               for r in rows)):
            continue
        by_chrom[chrom].append((start,end,gene,strand,ac))

    mapped = {}
    for chrom,chosen in by_chrom.items():
        # A sweep avoids comparing every annotated transcript with every locus.
        spans_here = sorted(spans[chrom])
        seen = []
        j = 0
        for start,end,gene,strand,ac in sorted(chosen):
            while j<len(spans_here) and spans_here[j][0]<end+3000:
                seen.append(spans_here[j])
                j += 1
            seen = [r for r in seen if r[1]>start-3000]
            other = {(a,b) for a,b,g in seen if g!=gene and a<end+3000}
            starts = {(a-30,a+300) if strand=='+' else (b-300,b+30)
                      for _,_,a,b,*_ in records[gene]}
            length = end-start
            rec = dict(chrom=chrom,strand=strand,accession=ac,start=start,end=end)
            for name,l,r,minimum in [('promoter',-30,300,100),('early_body',2000,min(length,10000),1000),
                                     ('full_body',2000,length,1000),('distal',10000,length,1000),
                                     ('acetyl',-3000,3000,1000)]:
                left,right = (start+l,start+r) if strand=='+' else (end-r,end-l)
                parts = list(pieces(left,right,other if name in ('promoter','acetyl') else other|starts))
                rec[name] = parts if sum(b-a for a,b in parts)>=minimum else []
            mapped[gene] = rec
    return mapped


def reduce_tags(pos,weights,regions,size):
    if (np.any(pos<1) or not np.isfinite(weights).all() or np.any(weights<=0)
            or not np.issubdtype(pos.dtype,np.integer)):
        raise ValueError('Invalid tag values')
    if not regions:
        return np.zeros(size)
    if np.any(np.diff(pos)<0):
        ix = np.argsort(pos)
        pos,weights = pos[ix],weights[ix]
    row,left,right = np.asarray(regions).T
    edges = np.searchsorted(pos,np.stack([left,right])+1)
    cumulative = np.r_[0.,np.cumsum(weights)]
    return np.bincount(row,weights=cumulative[edges[1]]-cumulative[edges[0]],minlength=size)


def effects(counts,clock,scale):
    if np.any(scale<=0) or not np.isfinite(scale).all() or not np.any(clock==0):
        raise ValueError('Invalid reference')
    scaled = counts*scale
    means = np.stack([scaled[...,clock==t].mean(-1) for t in np.unique(clock)],-1)
    return np.log2((1.+means[...,1:])/(1.+means[...,0:1]))


def alternate(bins,depth):
    selected = bins[np.min(bins,axis=1)>=20]
    if not len(selected):
        raise ValueError('No common reference')
    ratios = selected/np.exp(np.log(selected).mean(1,keepdims=True))
    med = np.median(ratios,axis=0)
    return 15.e6/med*np.exp(np.mean(np.log(med/depth))),len(selected)


def library(path,groups,size):
    counts = np.zeros(size)
    observed,bins,declared = {},{},{}
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if name=='tagInfo.txt':
                if declared:
                    raise ValueError('Duplicate tag metadata')
                for fields in csv.reader(io.TextIOWrapper(io.BytesIO(archive.extractfile(member).read())),
                                         delimiter='\t'):
                    if fields and fields[0] in CHROMS:
                        declared[fields[0]] = (int(fields[1]),float(fields[2]))
                continue
            chrom = name.removesuffix('.tags.tsv')
            if chrom not in CHROMS or chrom==name:
                continue
            if chrom in observed or not member.isfile():
                raise ValueError('Duplicate or malformed chromosome')
            table = pd.read_csv(io.BytesIO(archive.extractfile(member).read()),sep='\t',header=None,
                                usecols=[1,2,3,4],dtype={1:'category',2:np.int64,3:np.int8,4:float})
            if set(table[1])!={chrom} or not set(table[3])<={0,1}:
                raise ValueError('Invalid chromosome or strand')
            pos,weights = table[2].to_numpy(),table[4].to_numpy()
            counts += reduce_tags(pos,weights,groups.get(chrom,[]),size)
            bins[chrom] = np.bincount((pos-1)//100000,weights=weights)
            observed[chrom] = (len(pos),float(weights.sum()))
    if (not CHROMS-{'chrY'}<=set(observed) or set(observed)!=set(declared)
            or any(v!=declared[c] for c,v in observed.items())):
        raise ValueError('Library totals differ from archive metadata',path.name,
                         {k:(observed.get(k),declared.get(k)) for k in set(observed)|set(declared)
                          if observed.get(k)!=declared.get(k)})
    return counts,bins,sum(v[1] for v in observed.values())


def verify_counts(genes,mapped,counts,old_windows,old):
    checked = {}
    for j,key in enumerate(POL[:3]):
        n = 0
        for i,gene in enumerate(genes):
            if gene not in mapped or not mapped[gene][key] or gene not in old_windows:
                continue
            if np.array_equal(old_windows[gene].get('intervals',{}).get(key),mapped[gene][key]):
                np.testing.assert_array_equal(counts[j,i],old[gene][key])
                n += 1
        if not n:
            raise ValueError('No matching small-panel intervals')
        checked[key] = n
    return checked


def load_inputs(root,source,axis):
    pins = {REPO/'docs/repeat_systems_polymerase_plan.md':PLAN,source:CATALOG,axis:AXIS,
            root/'sources/hg19-refGene.txt.gz':REF,
            root/'fetch.log':'2a3cb7b158227f68dd7a3df6c934b4dd535da70258f55292c7f1170a05641fab',
            root/'sources/GSE94062.soft':'6ba7fd18f3de134be6ee585cff3b10734a255e5af529697d034ac356b45d96b4',
            root/'sources/GSE94406.soft':'21e9be745ce2930b890b8052e09990d17d872159cb56822e80d965bbc041f2f0'}
    previous = {}
    for k,pin in PREVIOUS.items():
        path = REPO/f'results/flat90_pol2_{k}.json.gz'
        pins[path] = pin
        raw = path.read_bytes()
        if sha256(raw).hexdigest()!=pin:
            raise ValueError('Previous verification changed')
        previous[k] = json.loads(gzip.decompress(raw))
    if any(digest(k)!=pin for k,pin in pins.items()):
        raise ValueError('Unrecognized inputs')
    meta = {}
    for series in ('GSE94062','GSE94406'):
        for block in (root/f'sources/{series}.soft').read_text().split('^SAMPLE = ')[1:]:
            meta[block.splitlines()[0]] = block.splitlines()
    files = []
    for line in (root/'fetch.log').read_text().splitlines():
        pin,name = line.split('  ')
        gsm,title = name.removesuffix('.tag.tar.gz').split('_',1)
        fields = meta[gsm]
        if (f'!Sample_title = {title}' not in fields or '!Sample_source_name_ch1 = MCF10A' not in fields
                or '!Sample_organism_ch1 = Homo sapiens' not in fields
                or '!Sample_data_processing = Genome_build: hg19' not in fields
                or not any(x.startswith('!Sample_supplementary_file_1 = ') and x.endswith('/'+name)
                           for x in fields)):
            raise ValueError('Unexpected assay',gsm)
        path = root/'sources'/name
        if digest(path)!=pin or previous['score']['source_sha256'].get(gsm,pin)!=pin:
            raise ValueError('Tag archive changed')
        pins[path] = pin
        files.append(path)
    samples = [int(f.name[3:10]) for f in files]
    if samples!=[2467770,2467771,2467776,2467777,2467778,2467779,2474888,2474889,*range(2474895,2474900)]:
        raise ValueError('Invalid sample order')
    return files,previous,{k.name:v for k,v in pins.items()}


def summarize(genes,mapped,files,names,clock):
    n = len(genes)
    lengths = np.zeros((len(names),n),int)
    groups = defaultdict(list)
    for i,g in enumerate(genes):
        if g not in mapped:
            continue
        rec = mapped[g]
        for j,k in enumerate(names):
            for a,b in rec[k]:
                groups[rec['chrom']].append((j*n+i,a,b))
                lengths[j,i] += b-a
    totals,windows_count,binned = [],[],[]
    for path in files:
        resources()
        raw,bins,total = library(path,groups,n*len(names))
        print(path.name,total,flush=True)
        totals.append(total)
        windows_count.append(raw.reshape(len(names),n))
        binned.append(bins)
    # A bin absent at a chromosome end cannot be in the intersection.
    together = np.vstack([np.column_stack([d[c][:min(len(x[c]) for x in binned)] for d in binned])
                          for c in sorted(set.intersection(*(set(d) for d in binned)))])
    depth = np.array(totals)
    second,nbins = alternate(together,depth)
    counts = np.stack(windows_count,-1)
    counts[lengths==0] = np.nan
    summary = {}
    for j,key in enumerate(names):
        summary[key] = dict(mapped=int((lengths[j]>0).sum()),
                            ten=int((counts[j]>=10).all(-1).sum()),
                            thirty=int((counts[j]>=30).all(-1).sum()))
    arrays = dict(names=names,genes=genes,samples=[f.name[:10] for f in files],minutes=clock,
                  counts=counts,length=lengths,depth=depth,alternative=second,
                  log2fc=effects(counts,clock,15.e6/depth),sensitivity=effects(counts,clock,second))
    return arrays,dict(bins=nbins,depth=totals,windows=summary)


def main(root,source,axis):
    resources()
    files,previous,pins = load_inputs(root,source,axis)
    with np.load(axis) as bank:
        genes = bank['genes']
        expected = dict(zip(genes,bank['chromosome'],strict=True))
    with source.open() as f:
        lookup = synonyms([(r['symbol'],r['prev_symbol']) for r in csv.DictReader(f,delimiter='\t')
                           if r['status']=='Approved'],genes)
    if len(genes)!=19301 or not set(genes)<=lookup.keys():
        raise ValueError('Incomplete coding axis')
    with gzip.open(root/'sources/hg19-refGene.txt.gz','rt') as f:
        mapped = windows(csv.reader(f,delimiter='\t'),lookup,expected)
    target = root/'issued'
    target.mkdir()
    print('Loci',len(mapped),flush=True)
    metadata = dict(study=681,plan=PLAN,code=digest(Path(__file__)),pins=pins,loci=len(mapped),
                    extra_names=len(lookup)-len(genes),files={})
    with (target/'intervals.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(mapped,allow_nan=False).encode(),mtime=0))
    for label,subset,windows_used,times in [
            ('polymerase',files[:6],POL,[0,0,20,20,60,60]),
            ('histone',files[6:],MARK,[0,0,20,40,60,120,240])]:
        arrays,metadata[label] = summarize(genes,mapped,subset,windows_used,np.array(times))
        if label=='polymerase':
            np.testing.assert_array_equal(arrays['depth'],previous['score']['library_tags'])
            metadata['replayed'] = verify_counts(genes,mapped,arrays['counts'],
                previous['registration']['windows'],previous['score']['region_counts'])
        print(label,metadata[label],flush=True)
        with (target/(label+'.npz')).open('xb') as f:
            np.savez_compressed(f,**arrays)
    metadata['files'] = {p.name:digest(p) for p in sorted(target.iterdir())}
    if digest(Path(__file__))!=metadata['code']:
        raise ValueError('Implementation changed')
    with (target/'issued.json').open('x') as out:
        print(json.dumps(metadata,indent=2,allow_nan=False),file=out)
    print(digest(target/'issued.json'))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
