"""Study 738. Regional and splice annotations on the fixed MANE coding roster."""
import gzip
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np
from scripts import systems_architecture as base
from scripts.systems_promoters_issue import digest, guard, REPO

PLAN = 'f7407c421df73bacace61447e32884a94780b1a15da46945b7a9177a5252ec35'
PRIOR = '1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b'
SPLICE = ('leader','coding','stop','trailer','coding_density','phase0','phase1',
          'phase2','first_coding_nt','last_coding_nt','last_post_stop_nt')
RUNS = ('cores','runs','longest','sum_lengths','start_phase','end_phase','from_stop','to_end')
CODONS = tuple(map(''.join,product('ACGT',repeat=3)))
PAIRS = tuple(map(''.join,product('ACGT',repeat=2)))
INDEX = np.full(256,4,np.uint8)
INDEX[list(b'ACGT')] = np.arange(4)
CODE = ('scripts/systems_decay_atlas.py','tests/test_systems_decay_atlas.py',
        'scripts/systems_architecture.py','scripts/systems_chromatin.py')


def splice(exons,strand,start,size,total):
    """Count boundaries in transcript order using coordinates between bases."""
    ordered = sorted(exons)
    lengths = [hi-lo+1 for lo,hi in ordered]
    if (strand not in ('+','-') or not lengths or min(lengths)<=0 or sum(lengths)!=total
            or any(a[1]>=b[0] for a,b in zip(ordered,ordered[1:]))
            or start<0 or size<=0 or size%3 or start+size+3>total):
        raise ValueError('Invalid exon or coding bounds')
    cuts = np.cumsum(lengths if strand=='+' else lengths[::-1])[:-1]
    end = start+size
    coding = cuts[(cuts>start)&(cuts<end)]-start
    stop = ((cuts>=end)&(cuts<=end+3)).sum()
    after = cuts[cuts>end+3]
    phase = np.bincount(coding%3,minlength=3)
    return [(cuts<=start).sum(),len(coding),stop,len(after),1000.*len(coding)/size,
            *phase,coding[0] if len(coding) else size,size-coding[-1] if len(coding) else size,
            after[-1]-end-3 if len(after) else 0]


def runs(s):
    """Extend overlapping AUUUA cores on the transcript's T-encoded sequence."""
    intervals = {}
    cores = 0
    for hit in re.finditer(r'(?=ATTTA)',s):
        cores += 1
        i = hit.start()
        lo,hi = i,i+5
        while lo and s[lo-1]=='ATTT'[(lo-1-i)%4]:
            lo -= 1
        while hi<len(s) and s[hi]=='ATTT'[(hi-i)%4]:
            hi += 1
        intervals[lo,hi] = (lo-i)%4,(hi-1-i)%4
    if not intervals:
        return [0,0,0,0,*([np.nan]*4)]
    a,b = max(intervals,key=lambda t:(t[1]-t[0],-t[0]))
    return [cores,len(intervals),b-a,sum(v-u for u,v in intervals),*intervals[a,b],a,len(s)-b]


def counts(seq,start,size):
    data = INDEX[np.frombuffer(seq.encode('ascii'),dtype=np.uint8)]
    end = start+size
    if (start<0 or size<=0 or size%3 or end+3>len(data) or (data>3).any()
            or seq[end:end+3] not in base.STOPS):
        raise ValueError('Unrecognized transcript')
    x = data[start:end]
    last = data[end+3:]
    triplets = 16*x[0::3]+4*x[1::3]+x[2::3]
    width = len(triplets)//3
    codons = np.stack([np.bincount(v,minlength=64) for v in
                       (triplets,triplets[:width],triplets[len(triplets)-width:])])
    regions = data[:start],x,last,last[:200],last[-200:]
    pairs = np.stack([np.bincount(4*v[:-1]+v[1:],minlength=16) for v in regions])
    return codons,pairs


def extract(meta,identity,spans,seqs):
    ok = meta['valid']
    n = len(ok)
    features = np.full((n,len(SPLICE)+len(RUNS)),np.nan)
    codons = np.full((n,3,64),np.nan,dtype=np.float32)
    pairs = np.full((n,5,16),np.nan,dtype=np.float32)
    for count,i in enumerate(np.flatnonzero(ok)):
        if count%2048==0:
            base.ready()
        name = meta['transcript'][i]
        (attrs,_,strand,bounds,_), = identity[name]
        header,seq = seqs[name]
        if (attrs['gene_name']!=meta['genes'][i] or header.split()[0]!=name
                or spans[name].get('conflict')):
            raise ValueError('Changed gene or isoform')
        shape = base.geometry(spans[name],bounds,strand)
        original,flags = base.describe(seq,shape)
        np.testing.assert_array_equal(original,meta['features'][i])
        if flags!=(meta['non_aug'][i],meta['internal_stop'][i]):
            raise ValueError('Unexpected translation flags')
        total,size,start = shape[:3]
        cut = splice(spans[name]['exon'],strand,start,size,total)
        features[i] = cut+runs(seq[start+size+3:])
        codons[i],pairs[i] = counts(seq,start,size)

    v = features[ok]
    lengths = meta['features'][ok,:5]
    np.testing.assert_array_equal(v[:,:4].sum(1),lengths[:,4]-1)
    np.testing.assert_array_equal(v[:,5:8].sum(1),v[:,1])
    width = lengths[:,1]//3
    np.testing.assert_array_equal(codons[ok].sum(2),np.stack([width,width//3,width//3],1))
    first = lengths[:,[2,1,3]]
    regions = np.column_stack((first,np.minimum(first[:,[2,2]],200)))
    np.testing.assert_array_equal(pairs[ok].sum(2),np.maximum(regions-1,0))
    if (np.isnan(v[:,:15]).any() or not np.all(np.isnan(v[:,15:])==(v[:,11:12]==0))
            or len(set(meta['transcript'][ok]))!=ok.sum()):
        raise ValueError('Invalid support or repeated transcript')
    return dict(genes=meta['genes'],transcript=meta['transcript'],valid=ok,
        names=np.array(SPLICE+RUNS),features=features,codons=codons,pairs=pairs,
        codon_order=np.array(CODONS),pair_order=np.array(PAIRS),
        codon_blocks=np.array(['cds','first_third','last_third']),
        pair_blocks=np.array(['leader','cds','trailer','first200','last200']))


def issue(dest):
    root = dest.parent
    prior = root/'2026-12-18-systems-architecture'
    gtf = root/'2026-12-18-systems-chromatin/sources'/('MANE.GRCh38.v1.4.ensembl_genomic.gtf.gz')
    source = prior/'source/MANE.GRCh38.v1.4.ensembl_rna.fna.gz'
    directory = dest/'issued'
    packet,receipt = directory/'context.npz',directory/'issued.json'
    audit,original = prior/'issued/issued.json',prior/'issued/architecture.npz'
    sys.addaudithook(guard([audit,original,gtf,source,dest/'plan.md',packet,receipt]))
    if (digest(dest/'plan.md')!=PLAN or digest(audit)!=PRIOR or digest(original)!=
            '83bba13c4c9f09812927dec8c16caecec55d364e305c6e89c1d1b65a71a48a0f'):
        raise ValueError('Prior assignment or plan mismatch')
    code = {k:digest(REPO/k) for k in CODE}
    for path in (gtf,source):
        base.require(path,base.PINS[path.name])
    with np.load(original) as f:
        meta = {k:f[k] for k in ('genes','transcript','valid','features','non_aug','internal_stop')}
    if meta['valid'].shape!=(19301,) or meta['valid'].sum()!=18967:
        raise ValueError('Unexpected coverage')
    base.ready()
    with gzip.open(gtf,'rt') as f:
        annotations = base.annotation(f)
    base.ready()
    with gzip.open(source,'rt') as f:
        sequences = base.sequences(f)
    fields = extract(meta,*annotations,sequences)
    del annotations,sequences
    if code!={k:digest(REPO/k) for k in CODE}:
        raise ValueError('Code changed')
    directory.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**fields)
    with np.load(packet) as f:
        for k,v in fields.items():
            np.testing.assert_array_equal(f[k],v)
    z = fields['features'][fields['valid']]
    report = dict(study=738,plan=PLAN,code=code,prior=PRIOR,
        sources={p.name:base.PINS[p.name] for p in (source,gtf)},
        genes=len(meta['valid']),valid=len(z),with_coding_splice=int((z[:,1]>0).sum()),
        with_post_stop=int((z[:,3]>0).sum()),with_core=int((z[:,11]>0).sum()),
        with_multiple_runs=int((z[:,12]>1).sum()),with_long_run=int((z[:,13]>=9).sum()),
        summaries={k:np.nanpercentile(z[:,j],[25,50,75]).tolist() for j,k in enumerate(fields['names'])},
        files={packet.name:digest(packet)})
    with receipt.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    print('Issued',digest(receipt),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
