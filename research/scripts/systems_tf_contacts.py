"""Study 745. Distal TF support from basal MCF10A contacts and accessibility."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_tf_occupancy as occ
from scripts.systems_chromatin import digest, require
from scripts.systems_promoters_issue import guard, inventory, REPO, resources

PLAN = '524e386a8da2173e57b36d3ea371f260846df425c75b1ec3b9bc1d36bfbaafd4'
OCCUPANCY = 'd4b45863b72ceb1640405fb9d3637d157e591427ff4b5dcd17d0f3653d54638c'
CONTACTS = '7c1cb8c8e8c2b7da45ad10d0fdee4ea5dbd2af75299572465534a4628ae3118d'
SOURCE = 'GSE254045_MCF10A_merged_map_loopCalls.bedpe.gz'
URL = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254045/suppl/'+SOURCE
LAYERS = ('unfiltered','growth','low','paired','inclusive_paired','shifted_paired')
IDENTITY = ('genes','chromosome','ensembl','hgnc_id','transcript','strand','tss0',
            'eligible','promoter_shared','modeled')


def read_loops(path,sizes):
    """Use only the six genomic fields of each author call, retaining exact cis pairs."""
    seen = defaultdict(set)
    stats = Counter(rows=0,other=0,trans=0,duplicate=0,cis=0)
    widths = Counter()
    with gzip.open(path,'rt') as stream:
        for i,line in enumerate(stream):
            fields = line.split()[:6]
            if i==0 and fields=='chromosome1 x1 x2 chromosome2 y1 y2'.split():
                continue
            left,a,b,right,c,d = fields
            left,right = left.removeprefix('chr'),right.removeprefix('chr')
            stats['rows'] += 1
            if left not in occ.PRIMARY or right not in occ.PRIMARY:
                stats['other'] += 1
                continue
            x,y = (int(a),int(b)),(int(c),int(d))
            if not (0<=x[0]<x[1]<=sizes[left] and 0<=y[0]<y[1]<=sizes[right]):
                raise ValueError('Contact outside chromosome')
            if left!=right:
                stats['trans'] += 1
                continue
            x,y = sorted((x,y))
            pair = (*x,*y)
            if pair in seen[left]:
                stats['duplicate'] += 1
                continue
            seen[left].add(pair)
            stats['cis'] += 1
            widths[f'{x[1]-x[0]}x{y[1]-y[0]}'] += 1
    return {k:sorted(v) for k,v in seen.items()},dict(stats,widths=widths)


def geometry(loops,prior,sizes,panels):
    """Associate each TSS with the union of qualifying opposite anchors."""
    tss = prior['tss0']
    spans = defaultdict(list)
    for seq,pairs in loops.items():
        positions,ids = panels[seq][0]
        for a,b,c,d in pairs:
            for start,end,lo,hi in ((a,b,c,d),(c,d,a,b)):
                left = bisect_left(positions,start-1000)
                right = bisect_left(positions,end+1000)
                for j in range(left,right):
                    # The nearest covered base is lo on the right, hi-1 on the left.
                    if lo-positions[j]>=10000 or positions[j]-(hi-1)>=10000:
                        spans[ids[j]].append((lo,hi))
    stats = {k:np.zeros(len(tss),dtype=np.int64)
             for k in ('loop_count','distal_count','merged_count','merged_bp')}
    present = np.isin(prior['chromosome'],list(loops))
    ok = present&prior['eligible']
    shift_ok = ok.copy()
    windows = {s:[] for s in panels}
    for i,intervals in spans.items():
        seq = prior['chromosome'][i]
        union = occ.merge(intervals)
        stats['loop_count'][i] = len(intervals)
        stats['distal_count'][i] = len(set(intervals))
        stats['merged_count'][i] = len(union)
        stats['merged_bp'][i] = sum(b-a for a,b in union)
        windows[seq].extend((a,b,i,False) for a,b in union)
        outward = [(a+delta,b+delta,i,True) for a,b in union
                   for delta in [20000 if a>tss[i] else -20000]]
        if all(a>=0 and b<=sizes[seq] for a,b,_,_ in outward):
            windows[seq].extend(outward)
        else:
            shift_ok[i] = False
    stats.update(represented=present,has_contact=stats['loop_count']>0,shift_valid=shift_ok)
    growth,low = prior['available'][:,:2].T
    masks = dict(unfiltered=ok,growth=ok&growth,low=ok&low,paired=ok&growth&low,
                 inclusive_paired=ok&growth&low,shifted_paired=shift_ok&growth&low)
    return windows,stats,masks


def index_windows(rows):
    ordered = sorted(rows)
    starts = [lo for lo,_,_,_ in ordered]
    ends = np.maximum.accumulate([hi for _,hi,_,_ in ordered]).tolist()
    return starts,ends,ordered


def matches(start,end,index,context,tss):
    """Return unique (gene, layer) support for this cluster across every loop."""
    starts,ends,ordered = index
    left,right = bisect_right(ends,start),bisect_left(starts,end)
    if left>=right:
        return set()
    centers,_,(growth,low,both) = context
    positions = centers[0]
    overlaps_promoter = bisect_left(positions,start-1000)<bisect_left(positions,end+1000)
    found = set()
    for a,b,i,shifted in ordered[left:right]:
        lo,hi = max(start,a),min(end,b)
        if lo>=hi or start-1000<=tss[i]<end+1000:
            continue
        paired = occ.touches(both,lo,hi)
        if shifted:
            if paired and not overlaps_promoter:
                found.add((i,'shifted_paired'))
            continue
        if paired:
            found.add((i,'inclusive_paired'))
        if overlaps_promoter:
            continue
        found.add((i,'unfiltered'))
        for label,flag in (('growth',occ.touches(growth,lo,hi)),('low',occ.touches(low,lo,hi)),
                           ('paired',paired)):
            if flag:
                found.add((i,label))
    return found


def scan(path,prior,sizes,panels,factors,windows):
    """Stream pooled TF clusters once. Deduplication is by locus and factor."""
    names = {name:i for i,name in enumerate(factors)}
    if len(names)!=len(factors):
        raise ValueError('Repeated factor')
    tss = prior['tss0']
    out = {k:np.zeros((len(tss),len(names)),np.uint16) for k in LAYERS}
    index = {s:index_windows(rows) for s,rows in windows.items()}
    stats = Counter(used=0,other=0,duplicate_hits=0)
    seen = set()
    with gzip.open(path,'rt') as stream:
        for line in stream:
            seq,a,b,factor,score,labels = line.rstrip('\n').split('\t')
            seq = seq.removeprefix('chr')
            if seq not in panels:
                stats['other'] += 1
                continue
            start,end = int(a),int(b)
            if not (0<=start<end<=sizes[seq] and factor in names and labels and 0<=int(score)<=1000):
                raise ValueError('Invalid TF record')
            stats['used'] += 1
            if stats['used']%1000000==0:
                print('TF records',stats['used'],flush=True)
                resources()
            hits = matches(start,end,index[seq],panels[seq],tss)
            if not hits:
                continue
            j = names[factor]
            key = (seq,start,end,j)
            if key in seen:
                stats['duplicate_hits'] += 1
                continue
            seen.add(key)
            for i,layer in hits:
                if out[layer][i,j]==65535:
                    raise OverflowError('Excess clusters per contact')
                out[layer][i,j] += 1
    stats['distinct_hits'] = len(seen)
    return out,stats


def summarize(prior,features,counts,masks,local,codes):
    for sub,parent in [('paired','growth'),('paired','low'),('growth','unfiltered'),
                       ('low','unfiltered'),('paired','inclusive_paired')]:
        if (counts[sub]>counts[parent]).any():
            raise ValueError('Inconsistent nested support')
    modeled = prior['modeled']
    stats = {}
    for layer,z in counts.items():
        active = z.any(1)
        if (active&~(masks[layer]&features['has_contact'])).any():
            raise ValueError('Support outside assay mask')
        distinct = (z>0)&~local
        stats[layer] = dict(eligible=int(masks[layer].sum()),genes=int(active.sum()),
            with_contact=int((masks[layer]&features['has_contact']).sum()),clusters=int(z.sum()),
            connections=int(np.count_nonzero(z)),coding_connections=int(np.count_nonzero(z[:,codes>=0])),
            factors=int(z.any(0).sum()),modeled=int((active&modeled).sum()),
            added=int((active&~modeled).sum()),new_pairs=int(distinct.sum()),
            new_genes=int((active&~local.any(1)).sum()),new_unmodeled=int((active&~local.any(1)&~modeled).sum()))
    return stats


def issue(dest):
    root = dest.parent
    parent = root/'2026-12-18-systems-tf-occupancy'
    chrom = root/'2026-12-18-systems-chromatin'
    atlas = root/'2026-12-18-systems-atlas'
    source = dest/'source'/SOURCE
    track = parent/'source/clusters.bed.gz'
    external = [source,track,dest/'plan.md',chrom/'source.sha256',
                *(chrom/'sources'/k for k in (*occ.CHANNELS,'hg38.chrom.sizes'))]
    for folder,name in [(parent,'occupancy.npz'),(chrom,'priors.npz'),(atlas,'metadata.npz')]:
        external.extend([folder/'issued'/name,folder/'issued/issued.json'])
    out = dest/'issued'
    path = out/'contacts.npz'
    sys.addaudithook(guard([*external,path,out/'issued.json']))
    require(dest/'plan.md',PLAN)
    require(REPO/'docs/repeat_systems_tf_contacts_plan.md',PLAN)
    require(source,CONTACTS)
    require(track,occ.TRACK)
    resources()
    prior,sizes,panels = occ.load(root)
    bank = inventory(parent/'issued',OCCUPANCY,['occupancy.npz'])
    with np.load(bank['occupancy.npz']) as f:
        for k in IDENTITY:
            np.testing.assert_array_equal(prior[k],f[k])
        np.testing.assert_array_equal(prior['available'][:,:2],f['available'])
        local = f['paired']>0
        factors,codes = f['factors'].tolist(),f['factor_index']
    if len(factors)!=340 or len(set(factors))!=340:
        raise ValueError('Different factor roster')
    gene_index = {name:i for i,name in enumerate(prior['genes'])}
    np.testing.assert_array_equal(codes,[gene_index.get(k,-1) for k in factors])
    loops,source_stats = read_loops(source,sizes)
    windows,features,masks = geometry(loops,prior,sizes,panels)
    counts,run = scan(track,prior,sizes,panels,factors,windows)
    occupancy = json.loads((parent/'issued/issued.json').read_text())
    for k,v in occupancy['records'].items():
        if run[k]!=v:
            raise ValueError('Different TF record counts')
    layers = summarize(prior,features,counts,masks,local,codes)
    resources()
    out.mkdir()
    with path.open('xb') as f:
        np.savez_compressed(f,**{k:prior[k] for k in IDENTITY},available=prior['available'][:,:2],
            factors=factors,factor_index=codes,**features,**counts,**{'mask_'+k:v for k,v in masks.items()})
    receipt = dict(study=745,plan=PLAN,source=dict(url=URL,contacts=CONTACTS,occupancy=OCCUPANCY,
        track=occ.TRACK,chromatin=occ.CHROMATIN,atlas=occ.ATLAS,peaks=occ.chrom.SOURCE),
        loops=source_stats,by_chromosome={s:len(rows) for s,rows in loops.items()},records=run,
        coverage=dict(genes=len(local),factors=len(factors),coding_factors=int((codes>=0).sum()),
            genes_with_contact=int(features['has_contact'].sum()),
            promoter_loop_links=int(features['loop_count'].sum()),merged_regions=int(features['merged_count'].sum()),
            merged_bases=int(features['merged_bp'].sum()),layers=layers),files={path.name:digest(path)})
    with (out/'issued.json').open('x') as f:
        print(json.dumps(receipt,indent=2,allow_nan=False),file=f)
    print('issued.json',digest(out/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())

