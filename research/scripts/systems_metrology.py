"""Study 609. Offline extraction of independent technical reference RNA contrasts."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import warnings

import numpy as np

from scripts import systems_egf_reference as annotation

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'docs/systems_metrology_plan.md':'2c8c144702bda8732954e4f2ac45e54af3587379212947705a04f252231eb61d',
    'scripts/systems_egf_reference.py':'c6c2b337e3954baef984b4e4a494fc941c03c8d721428f34873c4c17dabc8449',
}
INPUTS = {
    'GSE9819-GPL6244_series_matrix.txt.gz':'cffb64f0e3febf5d77f9fe40a045afcbc1a3e64be5bf66e559195e71a88c6200',
    'GSE13072-GPL5188_series_matrix.txt.gz':'3b8027edad5ee5e1748139809f658cd4d3ea63c33c8b39fd6c2855fe0e81deaa',
    'GSE49712_series_matrix.txt.gz':'42cdcaff886236d34d977b4e8b2ddfa44641d0f9426bbf34fdc62b8a164b03ea',
    'GSE49712_HTSeq.txt.gz':'140d51760f31753e27f02e4f50dc7a2e88a80304a4fcb83cde08a2cfcc884f57',
}
HTSEQ = {'no_feature','ambiguous','too_low_aQual','not_aligned','alignment_not_unique'}
COLUMNS = [f'{arm}_{k}' for arm in 'AB' for k in range(1,6)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sample_layout(platform):
    if platform=='GPL6244':
        order = [(a,d*2+r) for d in (0,1) for a in ('Universal','Brain') for r in (1,2)]
        titles = [f'{a}_ProtocolG_rep{r}' for a,r in order]
        sources = [('Stratagene Universal Human Reference RNA (Catalog #740000)' if a=='Universal'
                    else 'Ambion Human Brain Reference RNA (Catalog #6050)') for a,r in order]
        start = 247678
    elif platform=='GPL5188':
        blocks = [('MU','reference'),('MU','brain'),('VT','brain'),('VT','reference')]
        titles = [f'{b} {a} technical replicate {r}' for b,a in blocks for r in range(1,6)]
        sources = [('Universal Human Reference RNA' if a=='reference' else 'Brain Reference RNA')
                   for b,a in blocks for _ in range(5)]
        start = 327360
    else:
        require(platform=='GPL11154','Unsupported platform')
        titles = [f'{a} replicate {r}' for r in range(1,6) for a in 'AB']
        sources = ['Strategene Universal Human Reference RNA (UHRR) from 10 human cell lines',
                   'Ambion Human Brain Reference RNA (HBRR)']*5
        start = 1206234
    return [f'GSM{start+i}' for i in range(len(titles))],titles,sources


def check_groups(platform,meta,header):
    ids,titles,sources = sample_layout(platform)
    require(header==['ID_REF',*ids], 'Matrix sample order')
    # VT source/catalog annotations are opposite to both title and submitted
    # filename. Verify that exact conflict, then quarantine both directions.
    submitted = sources[:10]*2 if platform=='GPL5188' else sources
    for key,expected in [('geo_accession',ids),('platform_id',[platform]*len(ids)),
                         ('title',titles),('source_name_ch1',submitted)]:
        require(meta.get(key)==[expected], 'Sample identity error: '+key)
    if platform=='GPL5188':
        labels = ['catalog no. '+('6050' if 'Brain' in s else '740000') for s in submitted]
        require(meta['characteristics_ch1']==[submitted,labels], 'Exon catalog mismatch')
        files = [Path(url).name for url in meta['supplementary_file'][0]]
        tags = [f'SR20070419HEX{i:02d}' for i in range(1,11)]
        tags += [f'{brand}_{tag}' for brand in ('ambion','stratagene')
                 for tag in ('A1','A2','A3','K1','K2')]
        require(files==[f'{g}_{t}.CEL' for g,t in zip(ids,tags,strict=True)], 'Exon file mismatch')
        require(any(all('plier-gcbg-sketch' in s for s in line)
                    for line in meta['description']), 'Expected linear PLIER intensities')
    elif platform=='GPL6244':
        labels = [f'Samples labeling and hybridization day {i//4+1}, replicate {i%2+1}' for i in range(8)]
        require(labels in meta['description'], 'Wrong labeling day')
        require(all('RMA' in s for s in meta['data_processing'][0]), 'Expected RMA')
    else:
        labels = ['ercc: 2% by volume of ERCC mix #1','ercc: 2% by volume of ERCC mix #2']*5
        require(labels in meta['characteristics_ch1'], 'Wrong sequencing references')
        require(meta['library_strategy']==[['RNA-Seq']*10], 'Incorrect library')
    return [[g for g,s in zip(ids,sources,strict=True) if role in s] for role in ('Universal','Brain')]


def read_samples(stream,platform):
    meta = defaultdict(list)
    for line in stream:
        if line.strip()==b'!series_matrix_table_begin':
            break
        if line.startswith(b'!Sample_'):
            key,*fields = next(csv.reader([line.decode()],delimiter='\t'))
            meta[key.removeprefix('!Sample_')].append(fields)
    else:
        raise ValueError('Missing matrix boundary')
    header = next(csv.reader([next(stream).decode()],delimiter='\t'))
    samples = np.array(check_groups(platform,meta,header))
    return samples, [header.index(g)-1 for g in samples.ravel()]


def read_array(path, platform, mapping):
    with gzip.open(path,'rb') as stream:
        samples,columns = read_samples(stream,platform)
        values = np.empty((len(mapping),len(columns)))
        seen = {}
        for line in stream:
            if line.strip()==b'!series_matrix_table_end':
                break
            key = line.partition(b'\t')[0].strip(b'"').decode()
            if key not in mapping:
                continue
            fields = line.rstrip().split(b'\t')
            require(len(fields)==1+len(columns) and key not in seen,'Probe duplicates or width mismatch')
            seen[key] = len(seen)
            values[seen[key]] = fields[1:]
        else:
            raise ValueError('Missing matrix end')
    return samples,list(seen),values[:len(seen),columns].reshape(len(seen),2,-1)


def count_matrix(header,rows):
    require(header==COLUMNS, 'A/B count order')
    genes,values,seen = [],[],set()
    spikes = summary = 0
    for name,*fields in rows:
        require(name not in seen and len(fields)==len(header), 'Repeated name or count width')
        seen.add(name)
        if re.fullmatch(r'ERCC-[0-9]{5}',name):
            spikes += 1
        elif name in HTSEQ:
            summary += 1
        else:
            require(all(v.isdecimal() for v in fields),'Non-integer raw counts')
            genes.append(name)
            values.append([int(v) for v in fields])
    counts = np.asarray(values,dtype=np.int64)
    factors = annotation.median_ratios(counts)
    return genes,counts,factors,dict(spikes=spikes,htseq=summary,endogenous=len(genes),
        normalization_genes=int((counts>0).all(1).sum()),factors=factors.tolist())


def unique_count_genes(ids,names):
    grouped = Counter(names[k] for k in ids if k in names)
    return {k:names[k] for k in ids if k in names and grouped[names[k]]==1}


def log2(values):
    return np.log2(values,out=np.full_like(values,np.nan,dtype=float),where=values>0)


def probe_effect(values,log_scale):
    means = values.mean(axis=2)
    if not log_scale:
        means = log2(means)
    return means[:,1]-means[:,0]


def measurements(values,offsets,log_scale,blocks=False):
    """Keep the original probe aggregation and perturb one arm at a time."""
    require(values.ndim==3 and values.shape[1]==2 and values.shape[2]>=2 and
            np.isfinite(values).all() and (log_scale or values.min()>=0), 'Invalid signals')
    sizes = np.diff(offsets)
    require(offsets[0]==0 and offsets[-1]==len(values) and sizes.min()>0,'Invalid probe groups')
    n = values.shape[2]
    # Process genes with equal numbers of probes together, preserving their exact medians.
    groups = []
    for size in np.unique(sizes):
        genes = np.flatnonzero(sizes==size)
        groups.append((genes,offsets[genes,None]+np.arange(size)))

    def collapse(x):
        out = np.empty((len(sizes),*x.shape[1:]))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='All-NaN slice encountered')
            for genes,indices in groups:
                out[genes] = np.nanmedian(x[indices],axis=1)
        return out

    def support(effects):
        return np.add.reduceat(np.isfinite(effects).astype(np.int64),offsets[:-1])

    effects = probe_effect(values,log_scale)
    contrasts = collapse(effects)
    valid = support(effects)
    stable = np.isfinite(contrasts)
    leave_out = np.empty((len(sizes),2,n))
    means = values.mean(axis=2)
    for arm in range(2):
        for j in range(n):
            reduced = means.copy()
            reduced[:,arm] = np.delete(values[:,arm],j,axis=1).mean(axis=1)
            if not log_scale:
                reduced = log2(reduced)
            delta = reduced[:,1]-reduced[:,0]
            leave_out[:,arm,j] = collapse(delta)
            stable &= support(delta)==valid
    tech = (n-1)*leave_out.var(axis=2).sum(axis=1)
    tech[~np.isfinite(contrasts)] = np.nan
    block_var = np.full(len(sizes),np.nan)
    if blocks:
        first,last = np.split(values,2,axis=2)
        block_var = ((collapse(probe_effect(first,log_scale))-collapse(probe_effect(last,log_scale)))/2)**2
    reps = collapse(values)
    logs = reps if log_scale else log2(reps)
    levels = reps.mean(axis=2) if log_scale else log2(reps.mean(axis=2))
    return dict(values=np.exp2(reps) if log_scale else reps,log2_values=logs,log2_mean=levels,
                log2fc=contrasts,log2_replicate_var=logs.var(axis=2,ddof=1),
                technical_var=tech,jackknife=leave_out,block_var=block_var,
                probes=sizes,valid_probes=valid,stable_support=stable)



def emit(folder,name,samples,ids,mapping,index,values,log_scale,raw=None,factors=None):
    order = np.array(sorted((i for i,k in enumerate(ids) if k in mapping),
                            key=lambda i:(mapping[ids[i]],ids[i])))
    probes = np.array([ids[i] for i in order])
    genes,starts = np.unique([mapping[k] for k in probes],return_index=True)
    offsets = np.r_[starts,len(probes)]
    hgnc,ensembl = zip(*(index[g] for g in genes),strict=True)
    require(len(set(hgnc))==len(genes) and min(map(len,hgnc))>0, 'Ambiguous HGNC IDs')
    require(samples.shape==values.shape[1:] and len(values)==len(ids), 'Malformed sample dimensions')
    signals = values[order]
    packet = measurements(signals,offsets,log_scale,blocks=name=='GPL6244')
    packet.update(genes=genes,hgnc_id=np.asarray(hgnc),ensembl=np.asarray(ensembl),samples=samples,
                  groups=np.array(['universal','brain']),offsets=offsets,probe_id=probes,
                  probe_values=np.exp2(signals) if log_scale else signals,
                  native_scale=np.array('log2' if log_scale else 'linear'))
    if raw is not None:
        packet.update(raw_counts=raw[order].reshape(len(order),2,-1),size_factors=factors.reshape(2,-1))
    path = folder/(name+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,**packet)
    table = folder/(name+'.csv.gz')
    with table.open('xb') as stream, gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as out:
        columns = ('genes','hgnc_id','ensembl','log2_mean','log2fc','technical_var','log2_replicate_var',
                   'probes','valid_probes','stable_support','block_var','values','log2_values')
        fields = {}
        for k in columns:
            x = packet[k]
            if x.ndim==1:
                fields[k] = x
            elif x.ndim==2:
                for j,group in enumerate(packet['groups']):
                    fields[k+'_'+group] = x[:,j]
            else:
                for j,row in enumerate(samples):
                    for i,gsm in enumerate(row):
                        fields[k+'_'+gsm] = x[:,j,i]
        out.write((','.join(fields)+'\n').encode())
        for row in zip(*fields.values(),strict=True):
            out.write((','.join(map(str,row))+'\n').encode())
    return dict(genes=len(genes),probes=len(probes),samples=samples.tolist(),
                finite=int(np.isfinite(packet['log2fc']).sum()),
                valid_variance=int(np.isfinite(packet['technical_var']).sum()),
                stable_support=int(packet['stable_support'].sum()),npz_sha256=annotation.sha(path),
                table_sha256=annotation.sha(table))


def extract(sources,annotations,out):
    code = PINS | {k:annotation.sha(ROOT/k) for k in ('scripts/systems_metrology.py',
                                                       'tests/test_systems_metrology.py')}
    # Pin only the three independent identity resources. Never call registration() or
    # access any experiment matrix associated with the previous study.
    prior = {annotation.SOURCES[k][0]:annotation.SOURCES[k][1] for k in ('hgnc','clusters','exons')}
    def validate():
        for base,pins in [(ROOT,code),(sources,INPUTS),(annotations,prior)]:
            for k,pin in pins.items():
                require(annotation.sha(base/k)==pin,'Source hash mismatch '+k)
    validate()
    with (annotations/annotation.SOURCES['hgnc'][0]).open() as f:
        catalog = list(csv.DictReader(f,delimiter='\t'))
    names,entrez,ensembl = annotation.identities(catalog)
    index = {d['symbol']:(d['hgnc_id'],d['ensembl_gene_id']
                         if ensembl.get(d['ensembl_gene_id'])==d['symbol'] else '')
             for d in catalog if d['status']=='Approved'}
    del catalog
    with gzip.open(sources/'GSE49712_series_matrix.txt.gz','rb') as f:
        seq_samples,_ = read_samples(f,'GPL11154')
    with gzip.open(sources/'GSE49712_HTSeq.txt.gz','rt') as f:
        stream = csv.reader(f,delimiter='\t')
        keys,raw,factors,qc = count_matrix(next(stream),stream)
    require(qc['spikes']==92 and qc['htseq']==5 and qc['endogenous']==21619, 'Count row census')
    out.mkdir(exist_ok=False)
    excluded = out.parent/'quarantine'
    excluded.mkdir(exist_ok=False)
    report,vt = {},{}
    report['RNAseq'] = emit(out,'RNAseq',seq_samples,keys,unique_count_genes(keys,names),index,
                             (raw/factors).reshape(len(raw),2,5),False,raw,factors)
    print('RNAseq',report['RNAseq'],flush=True)
    for platform,series,resource in [('GPL6244','GSE9819','clusters'),('GPL5188','GSE13072','exons')]:
        assignment = annotation.annotate(annotations/annotation.SOURCES[resource][0],names,entrez,
                                         resource=='exons')
        path = sources/(series+'-'+platform+'_series_matrix.txt.gz')
        samples,ids,values = read_array(path,platform,assignment)
        print(platform,len(assignment),'annotated,',len(ids),'represented',flush=True)
        if platform=='GPL5188':
            report['GPL5188_MU'] = emit(out,'GPL5188_MU',samples[:,:5],ids,assignment,index,
                                       values[:,:,:5],False)
            for name,step in [('VT_title',1),('VT_catalog',-1)]:
                vt[name] = emit(excluded,name,samples[::step,5:],ids,assignment,index,
                                values[:,::step,5:],False)
        else:
            report[platform] = emit(out,platform,samples,ids,assignment,index,values,True)
        print(platform,'saved',flush=True)
    validate()
    for folder,records in [(out,report),(excluded,vt)]:
        for name,row in records.items():
            for suffix,key in [('.npz','npz_sha256'),('.csv.gz','table_sha256')]:
                require(annotation.sha(folder/(name+suffix))==row[key], 'Changed reference packet')
    registration = dict(study=609,code=code,annotations=prior,sources=INPUTS,
                        tables=report,quarantine=vt,normalization=qc,numpy=np.__version__)
    manifest = out/'manifest.json'
    with manifest.open('x') as f:
        json.dump(registration,f,indent=2,allow_nan=False)
    print('Manifest',annotation.sha(manifest))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('sources','annotations','out'):
        parser.add_argument(key,type=Path)
    extract(**vars(parser.parse_args()))
