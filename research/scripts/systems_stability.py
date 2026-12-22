"""Study 634. Aligned external human RNA clocks, missingness and matched permutations."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest
import json
import math
from pathlib import Path
import platform
import re

import numpy as np
from scipy.stats import spearmanr


PLAN='ab9d5d6b8433f9a54a979f217e131214cd445486572ce66b3efea0420e2793f5'
ATLAS='76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62'
PINS='1d0d49c6d2e4752c60fac5c0471ef7adc5854ea44cc04efc69d2504384a0d516'
REVISION='65f4d950a0109f38201bac8495019dd797d97d5b030185e62915073236bc7863'
ROOT=Path(__file__).resolve().parents[1]
LINES=('MCF7','HEK293','HEK293_DRUID')


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def verified(path,pin):
    if sha(path)!=pin:
        raise ValueError(f'Unrecognized file {path.name}')
    return path


def conflicts(rows,genes):
    """Previous names and aliases disqualify an exact symbol only for another active locus."""
    links=defaultdict(set)
    for r in rows:
        if r['status']!='Approved':
            continue
        for field in ('alias_symbol','prev_symbol'):
            for label in r[field].split('|'):
                if label in genes and label!=r['symbol']:
                    links[label].add(r['symbol'])
    return dict(links)


def replicate(genes,rows,factor):
    pairs=list(rows)
    duplicate={g for g,n in Counter(g for g,_ in pairs).items() if n>1}
    unique={g:factor*float(v) for g,v in pairs if g not in duplicate and v not in ('NA','','NaN')}
    return np.array([unique.get(g,np.nan) for g in genes]),duplicate


def pair_filter(x):
    first,second=np.asarray(x,float).T
    good=np.isfinite(first)&np.isfinite(second)&(first>0)&(second>0)
    ok=good&(np.maximum(first,second)<=3*np.minimum(first,second))
    values=np.full(len(first),np.nan)
    values[ok]=np.sqrt(first[ok]*second[ok])
    return values,np.where(ok,'ok',np.where(good,'discordant','invalid'))


def _geo(x):
    """Mean on a log scale, missing where no source contributes."""
    valid=np.isfinite(x)
    n=valid.sum(1)
    out=np.full(len(n),np.nan)
    np.divide(np.log(np.where(valid,x,1.)).sum(1),n,out=out,where=n>0)
    return np.exp(out)


def aggregate(sources):
    if sources.ndim!=2 or sources.shape[1]!=3 or np.any(sources<=0.) or np.isinf(sources).any():
        raise ValueError('Require three positive or missing half-times')
    medians=np.nanmedian(sources,axis=0)
    if not np.isfinite(medians).all():
        raise ValueError('No positive supported median')
    standard=sources*(240./medians)
    valid=np.isfinite(standard)
    maximum=np.max(np.where(valid,standard,0.),axis=1)
    minimum=np.min(np.where(valid,standard,np.inf),axis=1)
    disagree=maximum>3*minimum
    def labs(x):
        return np.column_stack([_geo(x[:,:2]),x[:,2]])
    scaled=labs(standard)
    estimate=_geo(scaled)
    beyond=(estimate<15.)|(estimate>1440.)
    estimate[disagree|beyond]=np.nan
    return dict(source_median_min=medians,standardized_min=standard,external_raw_min=_geo(labs(sources)),
                external_min=estimate,span_conflict=disagree,beyond_limits=beyond,
                two_study=np.isfinite(scaled).all(1)&np.isfinite(estimate))


def combine(native,external):
    return np.where(np.isfinite(native),native,external)


def design(meta):
    abundance=meta['basal'][:,0]
    span=meta['span_bp']
    classes=np.zeros(len(span),int)
    classes[abundance==0]=1
    positive=abundance>0
    if positive.any():
        classes[positive]=2+(abundance[positive]>=np.median(abundance[positive]))
    known=np.isfinite(span)
    lengths=np.zeros(len(span),int)
    if known.any():
        lengths[known]=1+(span[known]>=np.median(span[known])).astype(int)
    # Separate direct, peer-supported and resource-only genes.
    group=meta['modeled'].astype(int)+2*(meta['pathway_reachable']|meta['gpr_reachable'])
    return np.column_stack([group,np.isfinite(meta['rna_half_min']),classes,lengths])


def shuffled(values,strata,seed):
    """Use a single permutation for each paired multivariate row."""
    joined=np.column_stack([strata,np.isfinite(values)]).astype(int)
    groups=defaultdict(list)
    for i,group in enumerate(joined):
        if np.isfinite(values[i]).any():
            groups[tuple(group)].append(i)
    order=np.arange(len(joined))
    rng=np.random.default_rng(seed)
    for group in sorted(groups):
        who=groups[group]
        order[who]=rng.permutation(who)
    if not np.array_equal(joined,joined[order]) or not np.array_equal(np.sort(order),np.arange(len(order))):
        raise ArithmeticError('Changed support or stratum')
    return order


def compartments(rows,labels,genes,chromosome,ambiguous):
    by_region=defaultdict(set)
    by_symbol=defaultdict(set)
    by_id=defaultdict(set)
    ntimes=Counter(row[0] for row in rows)
    for key,gid,gene in labels:
        if key in ntimes:
            by_region[key].add((gid,gene))
            by_symbol[gene].add(key)
            by_id[gid].add(key)
    index=dict(zip(genes,range(len(genes))))
    aligned=np.full((len(index),2),np.nan)
    audit=Counter()
    for row in rows:
        key=row[0]
        if len(row)!=19 or row[17:] not in (['1','1'],['1','0'],['0','0']):
            raise ValueError('Bad compartment row or reliability')
        audit['rows']+=1
        audit['flagged_nuclear']+=int(row[17])
        audit['flagged_cytosolic']+=int(row[18])
        # S1's fourth coverage heading repeats the second. Apply the same
        # published depth criterion to all four ordered fields.
        if not all(math.isfinite(float(v)) and float(v)>=30 for v in row[13:17]):
            continue
        audit['rows_with_depth']+=1
        if row[17]=='0':
            continue
        audit['reliable_nuclear_rows']+=1
        audit['reliable_cytosolic_rows']+=int(row[18])
        if ntimes[key]!=1 or len(by_region[key])!=1:
            audit['missing_or_ambiguous_region']+=1
            continue
        gid,gene=next(iter(by_region[key]))
        if len(by_symbol[gene])!=1 or len(by_id[gid])!=1:
            audit['multiple_measured_regions']+=1
            continue
        m=re.search(r'(?:^|_)chr([0-9XYM]+)_',key)
        if gene not in index or gene in ambiguous:
            audit['missing_or_ambiguous_symbol']+=1
            continue
        i=index[gene]
        if m is None or m[1]!=chromosome[i]:
            audit['chromosome']+=1
            continue
        for j in range(2):
            if row[17+j]=='0':
                continue
            start=1+3*j
            times=np.asarray(row[start:start+3],float)
            rates=np.asarray(row[start+6:start+9],float)
            if (not np.all(times>0.) or not np.all(rates>0.)
                    or not np.allclose(times*rates,math.log(2.),rtol=1e-8,atol=1e-10)
                    or not math.isclose(rates[2],.5*(rates[0]+rates[1]),rel_tol=1e-8)):
                raise ValueError('Compartment rate mismatch')
            aligned[i,j]=times[2]
    audit['nuclear'],audit['cytosolic']=map(int,np.isfinite(aligned).sum(0))
    return aligned,dict(audit)


def columns(rows,line,genes):
    """Select published paired Schueler columns or the full-time-series DRUID fit."""
    if line=='HEK293_DRUID':
        expected=['','std','no_1','no_2','no_4','no_8','no_12','no_24','only3']
        indices=(1,)
        factor=60.
    elif line in LINES[:2]:
        expected=[f'{line}_RNA half-life (min) rep{i}' for i in [1,2]]
        indices=(1,2)
        factor=1.
    else:
        raise ValueError('Unrecognized line')
    if rows[0]!=expected:
        raise ValueError('Unexpected half-life header')
    values=[]
    for j in indices:
        aligned,duplicates=replicate(genes,((r[0],r[j]) for r in rows[1:]),factor)
        values.append(aligned)
    return np.array(values),duplicates


def source_identity(lines,series):
    expected={'GSE49831':('24417896','PRJNA215685'),'GSE99517':('29438994','PRJNA388686'),
              'GSE233546':('38753883','PRJNA976642')}
    def fields(key):
        return [r[len(key):].strip() for r in lines if r.startswith(key)]
    if series not in expected:
        raise ValueError('Source is outside the plan')
    pmid,project=expected[series]
    if (fields('!Series_geo_accession = ')!=[series] or fields('!Series_pubmed_id = ')!=[pmid]
            or fields('!Series_relation = BioProject: ')!=['https://www.ncbi.nlm.nih.gov/bioproject/'+project]):
        raise ValueError('Unexpected study identity')
    return project


def paired(a,b):
    joint=np.isfinite(a)&(a>0)&np.isfinite(b)&(b>0)
    x,y=a[joint],b[joint]
    valid=len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0
    return dict(n=len(x),rho=float(spearmanr(x,y).statistic) if valid else None,
                median_ratio=float(np.median(y/x)) if len(y) else None,
                over_3fold=int(np.count_nonzero(np.maximum(x,y)>3*np.minimum(x,y))))


def transfer(meta,raw,ambiguous):
    native=meta['rna_half_min']
    collision=np.array([g in ambiguous for g in meta['genes']])
    values,status=zip(*(pair_filter(raw[:,j]) for j in range(len(LINES))))
    pair=np.column_stack(values)
    literal=aggregate(pair)
    primary=pair.copy()
    primary[collision]=np.nan
    bundle=aggregate(primary)
    external=bundle['external_min']
    strata=design(meta)
    assigned=np.column_stack([strata,np.isfinite(primary)])
    order=shuffled(external,assigned,634)
    bundle.update(genes=meta['genes'],native_min=native,ambiguous=collision,replicates_min=raw,
                  sources=np.array(LINES),exact_only_min=literal['external_min'],
                  paired_min=primary,pair_status=np.column_stack(status),strata=strata,
                  external_shuffle_index=order,external_shuffle_min=external[order],
                  rna_half_min=combine(native,external),rna_shuffle_min=combine(native,external[order]))
    return bundle


def profiles(folder,genes):
    raw=[]
    counts={}
    def table(name,sep=' '):
        with gzip.open(folder/name,'rt') as f:
            return list(csv.reader(f,delimiter=sep))
    for line in LINES[:2]:
        rows=table(f'GSE49831_{line}_halflives.txt.gz')
        block,duplicates=columns(rows,line,genes)
        raw.append(block.T)
        counts[line]=dict(rows=len(rows)-1,duplicate_symbols=len(duplicates))
    tables=[table(f'GSE99517_HEK.4SU.HL.DRUID.{k}.csv.gz',',') for k in ('one','two')]
    ids=sorted({r[0] for rows in tables for r in rows[1:]})
    check=paired(*(columns(rows,LINES[2],ids)[0][0] for rows in tables))
    if check['n']!=12673 or round(check['rho'],2)!=.77:
        raise ValueError('Published paired DRUID coverage or agreement mismatch')
    druid=[columns(rows,LINES[2],genes) for rows in tables]
    counts['HEK293_DRUID']=dict(rows=[len(t)-1 for t in tables],paired=check,
                                duplicate_symbols=[len(d[1]) for d in druid])
    raw.append(np.column_stack([d[0][0] for d in druid]))
    return np.stack(raw,axis=1),counts


def plos(folder,meta,ambiguous):
    def read(name):
        with (folder/name).open(encoding='cp1252') as f:
            return list(csv.reader(f))
    measured,annot=read('s003.csv'),read('s005.csv')
    if (annot[0]!=['3’UTR ID','Gene ID','Gene Name'] or measured[0][0]!='3’UTR ID'
            or measured[0][3:7:3]!=['Nuclear Half-Life Average [min]','Cytosolic Half-Life Average [min]']
            or measured[0][17:]!=['Reliability of Nuclear Half-Life Estimate',
                                   'Reliability of Nuclear and Cytosolic Half-Life Estimate']):
        raise ValueError('Missing compartment markers or units')
    if not all(s.startswith('Mean Read Coverage ') for s in measured[0][13:17]):
        raise ValueError('Different read coverage layout')
    rates,report=compartments(measured[1:],annot[1:],meta['genes'],meta['chromosome'],ambiguous)
    expected=dict(rows=9852,flagged_nuclear=1326,flagged_cytosolic=251,rows_with_depth=8119,
                  reliable_nuclear_rows=1297,reliable_cytosolic_rows=251)
    if any(report[k]!=count for k,count in expected.items()):
        raise ValueError('Disagreement with published reliability criterion')
    return rates,report


def describe(x):
    y=x[np.isfinite(x)]
    return dict(n=len(y),percentiles_05_50_95=np.percentile(y,[5,50,95]).tolist() if len(y) else [])


def coverage(bundle,meta):
    reports={}
    native=bundle['native_min']
    support=bundle['strata'][:,0]
    for label,mask in [('all',np.ones(len(native),bool)),('direct',support==1),('peer',support==2),
                       ('other',support==0)]:
        fields=['native_min','external_min','external_raw_min','rna_half_min','exact_only_min',
                'nuclear_min','cytosolic_min']
        info={k:describe(bundle[k][mask]) for k in fields}
        info['n']=int(mask.sum())
        info['new']=int(sum(mask&~np.isfinite(native)&np.isfinite(bundle['external_min'])))
        info['two_study']=int(sum(mask&bundle['two_study']))
        info['two_study_new']=int(sum(mask&bundle['two_study']&~np.isfinite(native)))
        info['both_native_protein']=int(sum(mask&np.isfinite(meta['protein_half_min'])&
                                           np.isfinite(bundle['rna_half_min'])))
        info['nonunique_name']=int(sum(mask&bundle['ambiguous']))
        info['disagree']=int(sum(mask&bundle['span_conflict']))
        info['out_of_range']=int(sum(mask&bundle['beyond_limits']))
        info['fixed_whole']=int(sum(mask&np.isfinite(bundle['external_min'])&
                                    (bundle['external_shuffle_index']==np.arange(len(native)))))
        info['fixed_compartment']=int(sum(mask&np.isfinite(bundle['nuclear_min'])&
                                          (bundle['compartment_shuffle_index']==np.arange(len(native)))))
        retained=mask&np.isfinite(native)
        info['native_vs']={k:paired(native[retained],bundle[k][retained]) for k in
                           ('external_raw_min','external_min','external_shuffle_min','nuclear_min','cytosolic_min')}
        reports[label]=info
    return reports


def build(base,folder,output):
    code={n:sha(ROOT/n) for n in ('scripts/systems_stability.py','tests/test_systems_stability.py',
                                  'tests/test_systems_stability_issue.py')}
    code['docs/systems_stability_plan.md']=PLAN
    atlas=base/'2026-12-18-systems-atlas/issued'
    receipt=json.loads(verified(atlas/'issued.json',ATLAS).read_bytes())
    inputs={ROOT/k:v for k,v in code.items()}
    inputs[folder/'compartment_revision.md']=REVISION
    for line in verified(folder/'pinned.sha256',PINS).read_text().splitlines():
        pin,name=line.split('  ')
        inputs[folder/name]=pin
    catalog=base/'2026-12-18-systems-cell/sources/hgnc_complete_set.txt'
    inputs[catalog]=receipt['sources']['analyses/2026-12-18-systems-cell/sources/hgnc_complete_set.txt']
    inputs[atlas/'metadata.npz']=receipt['files']['metadata.npz']
    for path,pin in inputs.items():
        verified(path,pin)
    contextual=folder/'sources'
    projects={}
    for accession in ['GSE49831','GSE99517','GSE233546']:
        with gzip.open(contextual/(accession+'_family.soft.gz'),'rt') as f:
            projects[accession]=source_identity(f.read().splitlines(),accession)
    with np.load(atlas/'metadata.npz',allow_pickle=False) as f:
        m=dict(f)
    genes=m['genes']
    with catalog.open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    coding=sorted((r['symbol'],r['hgnc_id']) for r in rows if r['locus_group']=='protein-coding gene'
                  and r['status']=='Approved')
    if (len(genes)!=19301 or coding!=list(zip(genes,m['hgnc_id'])) or np.isfinite(m['rna_half_min']).sum()!=657):
        raise ValueError('Source coding axis mismatch')
    ambiguous=conflicts(rows,set(genes))
    del rows
    raw,lines=profiles(contextual,genes)
    bundle=transfer(m,raw,ambiguous)
    localized,summary=plos(contextual,m,ambiguous)
    order=shuffled(localized,bundle['strata'],1634)
    bundle.update(nuclear_min=localized[:,0],cytosolic_min=localized[:,1],compartment_shuffle_index=order,
                  nuclear_shuffle_min=localized[order,0],cytosolic_shuffle_min=localized[order,1])
    for j,label in enumerate(LINES):
        mask=~bundle['ambiguous']
        x=bundle['paired_min'][:,j]
        lines[label].update(technical=paired(*raw[mask,j].T),strict=describe(x),
                            paired_status=dict(Counter(bundle['pair_status'][mask,j])),
                            native=paired(bundle['native_min'],x))
    p=bundle['paired_min']
    cross={f'{a}_vs_{b}':paired(p[:,i],p[:,j]) for i,a in enumerate(LINES) for j,b in enumerate(LINES) if i<j}
    report=dict(study=634,code=code,atlas=ATLAS,pins=PINS,projects=projects,revision=REVISION,
                python=platform.python_version(),numpy=np.__version__,profiles=lines,
                cross_source=cross,compartments=summary,coverage=coverage(bundle,m))
    for path,pin in inputs.items():
        verified(path,pin)
    output.mkdir()
    with (output/'stability.npz').open('xb') as f:
        np.savez_compressed(f,**bundle)
    with np.load(output/'stability.npz',allow_pickle=False) as saved:
        if set(saved)!=set(bundle):
            raise ArithmeticError('Different fields on reload')
        for k,v in bundle.items():
            np.testing.assert_array_equal(saved[k],v)
    with (output/'conflicts.tsv').open('x') as out:
        print('symbol','other_approved_symbols',sep='\t',file=out)
        for g in sorted(ambiguous):
            print(g,'|'.join(sorted(ambiguous[g])),sep='\t',file=out)
    report['files']={k:sha(output/k) for k in ('stability.npz','conflicts.tsv')}
    with (output/'issued.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(report['coverage']['all'])
    print('Issued',sha(output/'issued.json'),report['files'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path,help='USB analyses directory')
    parser.add_argument('folder',type=Path,help='Registered source folder for study 634')
    parser.add_argument('output',type=Path,help='Fresh output directory')
    build(**vars(parser.parse_args()))
