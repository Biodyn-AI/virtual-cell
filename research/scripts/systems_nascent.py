"""Study 693. Constitutive intron and exon measurements on the 622 coding axis."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from score_exon_rna_transfer import TABLE_SHA, sample_groups
from zeisel_precursor import SOURCES, index_transcripts

PLAN = 'ab7a013dde1d631edd1e01c8013ce420bb220a2641efce4ab6ada625db5e4632'
AXIS = '28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'
STABILITY = '4381cbf1a76a4ee1362edfd187101db7da97ae560b594def99ab42b1c445247e'
FILES = ('scripts/systems_nascent.py','tests/test_systems_nascent.py',
         'scripts/score_exon_rna_transfer.py','scripts/zeisel_precursor.py')
CHANNELS = ['exon','intron','proximal','distal']
REPO = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def ready():
    if sys.platform=='darwin':
        while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            time.sleep(20)


def core_symbol(field):
    terms = [term.split(b' // ') for term in field.split(b' /// ')]
    if not terms or any(len(term)<2 for term in terms):
        return None
    symbols = {term[1].strip().decode() for term in terms}
    if len(symbols)==1 and not symbols.intersection({'','---'}):
        return symbols.pop()
    return None


def classify(left,right,gene,strand,core,transcripts):
    """Require agreement of all overlapping hg18 transcripts on strand and channel."""
    start,stop = right,left
    exonic,intronic = core,True
    for label,direction,a,b,exons in transcripts:
        if b<=left or a>=right:
            continue
        if label!=gene or direction!=strand or left<a or right>b:
            return None
        start,stop = min(start,a),max(stop,b)
        intronic &= not any(low<right and high>left for low,high in exons)
        exonic &= any(low<=left and high>=right for low,high in exons)
        if not (exonic or intronic):
            return None
    if start>=stop or right<=left or strand not in ('+','-'):
        return None
    position = ((left+right)*.5-start)/(stop-start)
    return int(intronic),position if strand=='+' else 1.-position


def rows(stream):
    for line in stream:
        if line.strip()==b'!platform_table_begin':
            break
    names = next(stream).strip().split(b'\t')
    columns = [names.index(k) for k in (b'ID',b'seqname',b'RANGE_STRAND',b'RANGE_START',
               b'RANGE_STOP',b'transcript_cluster_id',b'probe_count',b'level',b'gene_assignment',
               b'probeset_type')]
    checksum = hashlib.sha256()
    count = 0
    for line in stream:
        if line.strip()==b'!platform_table_end':
            break
        count+=1
        checksum.update(line)
        if count%100000==0:
            ready()
        row = line.rstrip(b'\r\n').split(b'\t')
        pid,chrom,strand,a,b,cluster,n,level,field,kind = (row[j] for j in columns)
        if kind!=b'main' or not cluster.isdigit():
            continue
        symbol = None
        if level==b'core':
            symbol = core_symbol(field)
            if symbol is None:
                # Any other named terms still count against cluster consensus.
                for term in field.split(b' /// '):
                    parts = term.split(b' // ')
                    if len(parts)>1 and parts[1].strip() not in (b'',b'---'):
                        yield 0,'','',0,0,int(cluster),0,'core',parts[1].strip().decode()
        if all(v.isdigit() for v in (a,b,n)) and strand in (b'+',b'-'):
            yield (int(pid),chrom.decode().removeprefix('chr'),strand.decode(),int(a),
                   int(b),int(cluster),int(n),level.decode(),symbol)
        elif symbol:
            yield 0,'','',0,0,int(cluster),0,'core',symbol
    if count!=1432155 or checksum.hexdigest()!=TABLE_SHA:
        raise ValueError('Unrecognized platform')


def annotation(table,eligible,regional):
    # Store fixed-width coordinates until all core assignments have voted.
    slots=np.empty(1432155,dtype=[('pid','i4'),('cluster','i4'),('chrom','i2'),('strand','i1'),
                                 ('left','i4'),('right','i4'),('core','?')])
    n,clusters = 0,{}
    chromosomes = sorted({c for _,c in eligible.values()}-{'unplaced'})
    code = {c:j for j,c in enumerate(chromosomes)}
    for pid,chrom,strand,a,b,k,count,level,symbol in table:
        core = level=='core' and bool(symbol)
        if core:
            clusters[k] = symbol if clusters.get(k,symbol)==symbol else None
        if count>=4 and chrom in code and b>=a>0:
            slots[n] = pid,k,code[chrom],1 if strand=='+' else -1,a-1,b,core
            n+=1
    mapped = np.empty(n,dtype=[('pid','i4'),('gene_index','i4'),('cluster','i4'),('strand','i1'),
                               ('left','i4'),('right','i4'),('fraction','f8'),('channel','i1')])
    size = 0
    for i,(pid,k,c,s,left,right,core) in enumerate(slots[:n]):
        if i and i%100000==0:
            ready()
        gene = clusters.get(int(k))
        chrom = chromosomes[c]
        if gene not in eligible or eligible[gene][1]!=chrom:
            continue
        a,b = int(left),int(right)
        nearby = (record for block in range(a//50000,(b-1)//50000+1)
                  for record in regional.get(('chr'+chrom,block),()))
        outcome = classify(a,b,gene,'+' if s==1 else '-',bool(core),nearby)
        if outcome is not None:
            channel,fraction = outcome
            mapped[size] = pid,eligible[gene][0],k,s,a,b,fraction,channel
            size+=1
    mapped = mapped[:size]
    mapped.sort(order='pid')
    if not size or np.any(np.diff(mapped['pid'])<=0):
        raise ValueError('Empty or repeated probe identities')
    return {key:mapped[key].copy() for key in mapped.dtype.names}

def load_signal(stream,pid,*,allow_absent=False):
    samples,_,_,names = sample_groups('GSE24391')
    meta = {}
    for line in stream:
        if line.strip()==b'!series_matrix_table_begin':
            break
        if line.startswith((b'!Sample_title\t',b'!Sample_geo_accession\t',b'!Sample_platform_id\t')):
            key,*values = next(csv.reader([line.decode()],delimiter='\t'))
            meta[key]=values
    order = meta['!Sample_geo_accession']
    index = [order.index(s) for s in samples]
    if (len(order)!=21 or [meta['!Sample_title'][j] for j in index]!=names or
            set(meta['!Sample_platform_id'])!={'GPL5188'} or
            next(csv.reader([next(stream).decode()],delimiter='\t'))!=['ID_REF',*order]):
        raise ValueError('Unexpected groups or sample order')
    low,high = int(pid.min()),int(pid.max())
    lookup = np.full(high-low+1,-1,np.int32)
    lookup[pid-low]=np.arange(len(pid))
    signals = np.full((len(pid),21),np.nan)
    for i,line in enumerate(stream):
        if line.strip()==b'!series_matrix_table_end':
            break
        if i and i%100000==0:
            ready()
        name,_,rest = line.partition(b'\t')
        name = name.strip(b'"')
        if not name.isdigit() or not low<=int(name)<=high:
            continue
        j = lookup[int(name)-low]
        if j>=0:
            vals = rest.split()
            if np.isfinite(signals[j,0]) or len(vals)!=21:
                raise ValueError('Invalid or duplicate probe row')
            signals[j]=[float(vals[k]) for k in index]
            if not np.isfinite(signals[j]).all():
                raise ValueError('Nonfinite measured probe row')
    # The array platform enumerates probes omitted from the deposited matrix.
    # Preserve missing rows with an explicit presence mask in the release.
    present = np.isfinite(signals[:,0])
    if not present.any() or (not allow_absent and not present.all()):
        raise ValueError('Missing array value or probe')
    return signals.reshape(-1,7,3)


def summarize(x):
    """Treat the independent harvests at reference and query as two variance terms."""
    if x.ndim!=3 or x.shape[1:]!=(7,3) or not np.isfinite(x).all() or x.min()<=8:
        raise ValueError('Invalid retained probe')
    mean = x.mean(axis=2)
    full = np.log2(mean/mean[:,:1])
    typical = np.median(full,axis=0)
    mad = np.median(abs(full-typical),axis=0)
    drop = (x.sum(axis=2,keepdims=True)-x)/2
    omission = np.median(np.log2(drop/mean[:,:1,None]),axis=0)
    control = np.median(np.log2(mean[:,:,None]/drop[:,:1,:]),axis=0)
    omission[0]=control[0]=0.
    variance = 2*(omission.var(1)+control.var(1))
    return typical,variance,mad,omission,control


def channels(probes,n):
    accepted = (probes['intensity']>8.).all(axis=(1,2))
    probes['accepted'] = accepted
    index = probes['gene_index']
    shape = (4,n)
    out = {k:np.zeros(shape,np.int32) for k in ('mapped','retained')}
    keys = ('log2fc','variance','mad','omissions','control_omissions')
    for k in keys:
        out[k]=np.full((*shape,7,3) if 'omissions' in k else (*shape,7),np.nan)
    intron = probes['channel']==1
    proximal = probes['fraction']<.5
    for ch,mask in enumerate((~intron,intron,intron&proximal,intron&~proximal)):
        out['mapped'][ch]=np.bincount(index[mask],minlength=n)
        active = np.flatnonzero(mask&accepted)
        count = np.bincount(index[active],minlength=n)
        out['retained'][ch] = count
        active = active[np.argsort(index[active],kind='stable')]
        cuts = np.r_[0,count.cumsum()]
        valid = count>=4 if ch<2 else (count>=2)&(out['retained'][1]>=4)
        for i,j in enumerate(np.flatnonzero(valid)):
            if i and i%1500==0:
                ready()
            values = probes['intensity'][active[cuts[j]:cuts[j+1]]]
            for k,v in zip(keys,summarize(values),strict=True):
                out[k][ch,j] = v
    return out


def issue(folder):
    source = folder/'source'
    issued = folder/'issued'
    axis = folder.parent/'2026-12-18-systems-atlas'/'issued'/'metadata.npz'
    stability = folder.parent/'2026-12-18-systems-stability'/'issued_v2'/'stability.npz'
    inputs = {k:v for k,v in SOURCES.items() if not k.startswith('HuEx')}
    if (len(inputs)!=5 or digest(axis)!=AXIS or digest(stability)!=STABILITY
            or digest(folder/'plan.md')!=PLAN or any(digest(source/k)!=v for k,v in inputs.items())):
        raise ValueError('Unrecognized sources')
    code = {k:digest(REPO/k) for k in FILES}
    with np.load(axis) as bank, np.load(stability) as names:
        genes,chrom = bank['genes'],bank['chromosome']
        np.testing.assert_equal(names['genes'],genes)
        if len(genes)!=19301 or len(set(genes))!=19301:
            raise ValueError('Incorrect coding roster')
        ambiguous = names['ambiguous']
        eligible = {g:(i,chrom[i]) for i,g in enumerate(genes) if not ambiguous[i]}
    ready()
    regional,_ = index_transcripts(source,{})
    print('Transcript index',len(regional),flush=True)
    with gzip.open(source/'GPL5188_family.soft.gz.bytes0-104857599') as stream:
        probes = annotation(rows(stream),eligible,regional)
    del regional
    print('Constitutive probes',len(probes['pid']),flush=True)
    ready()
    with gzip.open(source/'GSE24391_series_matrix.txt.gz') as stream:
        probes['intensity'] = load_signal(stream,probes['pid'],allow_absent=True)
    probes['present'] = np.isfinite(probes['intensity'][:,0,0])
    print('Observed',int(probes['present'].sum()),'of',len(probes['pid']),flush=True)
    summary = channels(probes,len(genes))
    samples,minutes,_,_ = sample_groups('GSE24391')
    summary.update(genes=genes,chromosome=chrom,minutes=np.array(minutes[::3]),
                   samples=np.asarray(samples).reshape(7,3),channels=np.array(CHANNELS))
    valid = np.isfinite(summary['log2fc'][:,:,0])
    coverage = dict(present=int(probes['present'].sum()),mapped=summary['mapped'].sum(1).tolist(),retained=summary['retained'].sum(1).tolist(),
                    genes=valid.sum(1).tolist(),paired=int((valid[0]&valid[1]).sum()),
                    positional=int(valid.all(0).sum()))
    print(coverage,flush=True)
    if not coverage['positional'] or any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Coverage or program changed')
    issued.mkdir()
    files = {}
    for name,payload in [('probes.npz',probes),('nascent.npz',summary)]:
        ready()
        with (issued/name).open('xb') as f:
            np.savez_compressed(f,**payload)
        files[name]=digest(issued/name)
    with (issued/'issued.json').open('x') as out:
        print(json.dumps(dict(study=693,plan=PLAN,code=code,axis=AXIS,stability=STABILITY,
                              sources=inputs,coverage=coverage,files=files),indent=2),file=out)
    print('Issued',digest(issued/'issued.json'),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]))
