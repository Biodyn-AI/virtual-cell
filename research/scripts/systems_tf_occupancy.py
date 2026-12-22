"""Study 744. Cross-cell-type TF binding evidence at accessible human promoters."""
from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_chromatin as chrom
from scripts.systems_promoters_issue import ATLAS, CHROMATIN, REPO, inventory, resources

PLAN = 'b1e1aeaeba05695a320b6bfeb06331cd265f51721cb9e0a96e41853d666bec38'
TRACK = '542eb15d4d90236c2d3437b285396bbaddee023ca3d9d0e7efb767fcd1ef7899'
URL = 'https://hgdownload.soe.ucsc.edu/goldenPath/hg38/encRegTfbsClustered/encRegTfbsClusteredWithCells.hg38.bed.gz'
LAYERS = ('promoter','growth','low','paired','core_paired','upstream','upstream_paired')
PRIMARY = tuple(str(i) for i in range(1,23))+('X','Y')
CHANNELS = ('GSE320215_MCF10a.mRp.clN_peaks.narrowPeak.gz',
            'GSE247821_MCF10A_WT_calledPeaks.narrowPeak.gz')


def merge(spans):
    """Union of a single assay's intervals. All positions are half-open."""
    result = []
    for lo,hi in sorted(spans):
        if hi<=lo:
            raise ValueError('Nonpositive interval')
        if result and lo<=result[-1][1]:
            result[-1] = (result[-1][0],max(result[-1][1],hi))
        else:
            result.append((lo,hi))
    return result


def intersection(a,b):
    common = []
    i = j = 0
    while i<len(a) and j<len(b):
        lo,hi = max(a[i][0],b[j][0]),min(a[i][1],b[j][1])
        if lo<hi:
            common.append((lo,hi))
        if a[i][1]<=b[j][1]:
            i += 1
        else:
            j += 1
    return common


def index_intervals(spans):
    return [s for s,_ in spans],[e for _,e in spans]


def touches(index,lo,hi):
    starts,ends = index
    i = bisect_right(ends,lo)
    return lo<hi and i<len(starts) and starts[i]<hi


def access(a,b):
    left,right = merge(a),merge(b)
    return tuple(index_intervals(x) for x in (left,right,intersection(left,right)))


def center_index(pairs):
    ordered = sorted(pairs)
    return [v for v,_ in ordered],[i for _,i in ordered]


def shift(position,strand):
    if strand not in ('+','-'):
        raise ValueError('Unknown strand')
    return position+(-10000 if strand=='+' else 10000)


def hits(start,end,centers,tracks,upstream):
    """A distinct cluster contributes at most once to each gene in each layer."""
    pos,ids = centers
    growth,low,both = tracks
    for k in range(bisect_left(pos,start-1000),bisect_left(pos,end+1000)):
        c = pos[k]
        lo,hi = max(start,c-1000),min(end,c+1001)
        if upstream:
            layers = ['upstream']
            if touches(both,lo,hi):
                layers.append('upstream_paired')
        else:
            layers = ['promoter']
            if touches(growth,lo,hi):
                layers.append('growth')
            if touches(low,lo,hi):
                layers.append('low')
            if touches(both,lo,hi):
                layers.append('paired')
                if touches(both,max(lo,c-250),min(hi,c+251)):
                    layers.append('core_paired')
        yield ids[k],tuple(layers)


def scan(path,panels,sizes,n):
    """Stream the pooled BED without assuming factor order or genomic sorting."""
    run = Counter()
    cols = {}
    seen = set()
    with gzip.open(path,'rt') as stream:
        for line in stream:
            seq,left,right,factor,score,labels = line.rstrip('\n').split('\t')
            if not factor or not labels or not 0<=int(score)<=1000:
                raise ValueError('Invalid factor record')
            seq = seq.removeprefix('chr')
            if seq not in panels:
                run['other'] += 1
                continue
            seen.add(seq)
            start,end = int(left),int(right)
            if not 0<=start<end<=sizes[seq]:
                raise ValueError('Invalid genomic interval')
            if factor not in cols:
                cols[factor] = {k:np.zeros(n,np.uint16) for k in LAYERS}
            run['used'] += 1
            near,far,track = panels[seq]
            for locations,control in ((near,False),(far,True)):
                for gene,layers in hits(start,end,locations,track,control):
                    for layer in layers:
                        v = cols[factor][layer]
                        if v[gene]==65535:
                            raise OverflowError('Excess clusters per promoter')
                        v[gene] += 1
            if run['used']%1000000==0:
                print(run['used'],len(cols),flush=True)
                resources()
    names = sorted(cols)
    if not names or seen!=set(panels):
        raise ValueError('Incomplete primary chromosomes')
    counts = {k:np.column_stack([cols[s].pop(k) for s in names]) for k in LAYERS}
    return names,counts,run


def build_panels(prior,tracks):
    panels = {}
    tss = prior['tss0']
    for seq in PRIMARY:
        idx = np.flatnonzero(prior['eligible']&(prior['chromosome']==seq))
        near = center_index([(int(tss[i]),i) for i in idx])
        far = center_index([(shift(int(tss[i]),prior['strand'][i]),i) for i in idx
                            if prior['upstream_eligible'][i]])
        peaks = access(*[[(s,e) for s,e,_ in track.get(seq,[])] for track in tracks])
        panels[seq] = near,far,peaks
        for j,index in enumerate(peaks[:2]):
            available = seq in tracks[j]
            np.testing.assert_equal(prior['available'][idx,j],available)
            if available:
                overlap = [touches(index,c-1000,c+1001) for c in tss[idx]]
                np.testing.assert_equal(overlap,prior['overlap_bp'][idx,j]>0)
    return panels


def load(root):
    priors = root/'2026-12-18-systems-chromatin'
    base = root/'2026-12-18-systems-atlas/issued'
    meta = inventory(base,ATLAS,['metadata.npz'])
    link = inventory(priors/'issued',CHROMATIN,['priors.npz'])
    with np.load(meta['metadata.npz']) as f,np.load(link['priors.npz']) as p:
        for k in ('genes','chromosome','ensembl','hgnc_id'):
            np.testing.assert_equal(f[k],p[k])
        prior = dict(p)
        prior['modeled'] = f['modeled']
    if (len(prior['genes'])!=19301 or prior['modeled'].sum()!=6486 or
            prior['eligible'].sum()!=19062 or len(set(prior['genes']))!=19301):
        raise ValueError('Different gene catalog')
    chrom.require(priors/'source.sha256',chrom.SOURCE)
    checks = {name:h for h,name in (r.split() for r in (priors/'source.sha256').read_text().splitlines())}
    src = priors/'sources'
    for name in (*CHANNELS,'hg38.chrom.sizes'):
        chrom.require(src/name,checks['sources/'+name])
    sizes = {k.removeprefix('chr'):int(v) for k,v in (r.split() for r in
             (src/'hg38.chrom.sizes').read_text().splitlines())}
    tracks = [chrom.read_peaks(src/name,sizes)[0] for name in CHANNELS]
    return prior,sizes,build_panels(prior,tracks)


def summarize(prior,factors,counts):
    for sub,parent in [('paired','growth'),('paired','low'),('core_paired','paired'),
                       ('growth','promoter'),('low','promoter'),('upstream_paired','upstream')]:
        if (counts[sub]>counts[parent]).any():
            raise ValueError('Inconsistent nested cluster counts')
    available = prior['available'][:,:2]
    near = prior['eligible']
    far = near&prior['upstream_eligible']
    both = available.all(1)
    masks = dict(promoter=near,growth=near&available[:,0],low=near&available[:,1],
                 paired=near&both,core_paired=near&both,upstream=far,upstream_paired=far&both)
    direct = prior['modeled']
    index = {name:i for i,name in enumerate(prior['genes'])}
    codes = np.array([index.get(k,-1) for k in factors],int)
    loci = Counter(zip(prior['chromosome'][near],prior['tss0'][near]))
    report = dict(genes=len(near),factors=len(factors),coding_factors=int((codes>=0).sum()),
                  shared_start_genes=sum(n for n in loci.values() if n>1),
                  shared_promoter_genes=int(prior['promoter_shared'].sum()),layers={})
    for key,x in counts.items():
        mask = masks[key]
        active = x.any(1)
        if (active&~mask).any():
            raise ValueError('Connection on unavailable channel')
        report['layers'][key] = dict(eligible=int(mask.sum()),genes=int(active.sum()),
            clusters=int(x.sum()),connections=int(np.count_nonzero(x)),factors=int(x.any(0).sum()),
            coding_connections=int(np.count_nonzero(x[:,codes>=0])),
            direct=int((active&direct).sum()),added=int((active&~direct).sum()),
            eligible_other=int((mask&~direct).sum()))
    return report,codes,masks


def issue(dest):
    chrom.require(dest/'plan.md',PLAN)
    chrom.require(REPO/'docs/repeat_systems_tf_occupancy_plan.md',PLAN)
    bed = dest/'source/clusters.bed.gz'
    chrom.require(bed,TRACK)
    resources()
    prior,sizes,panels = load(dest.parent)
    names,counts,run = scan(bed,panels,sizes,len(prior['genes']))
    stats,codes,masks = summarize(prior,names,counts)
    resources()
    out = dest/'issued'
    out.mkdir()
    path = out/'occupancy.npz'
    keep = ('genes','chromosome','hgnc_id','ensembl','transcript','strand','tss0',
            'eligible','upstream_eligible','promoter_shared','modeled')
    with path.open('xb') as f:
        np.savez_compressed(f,**{k:prior[k] for k in keep},available=prior['available'][:,:2],
            factors=names,factor_index=codes,**counts,**{'mask_'+k:v for k,v in masks.items()})
    receipt = dict(study=744,plan=PLAN,source=dict(url=URL,track=TRACK,chromatin=CHROMATIN,
        peaks=chrom.SOURCE,atlas=ATLAS),records=run,coverage=stats,files={path.name:chrom.digest(path)})
    with (out/'issued.json').open('x') as f:
        print(json.dumps(receipt,indent=2,allow_nan=False),file=f)
    print('issued.json',chrom.digest(out/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
