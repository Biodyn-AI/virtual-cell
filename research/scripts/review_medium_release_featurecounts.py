"""Reconcile the release matrix, 31 featureCounts members and primary RNA scores."""
import argparse
import csv
import gzip
from io import TextIOWrapper
from math import isclose
from pathlib import Path
import re
import tarfile

import numpy as np

from score_flat90_transfer import RESULTS,read_json,require,save,sha


def compare_file(stream,expected,total):
    require(stream.readline().startswith('# Program:featureCounts v1.5.1'),'Unexpected featureCounts version')
    header=stream.readline().rstrip().split('\t')
    require(header[:6]==['Geneid','Chr','Start','End','Strand','Length'] and len(header)==7,'Raw featureCounts columns changed')
    seen=set();read_sum=0;n=0
    for line in stream:
        values=line.rstrip().split('\t')
        require(len(values)==7,'Invalid raw feature row')
        symbol=values[0];bases,count=map(int,values[-2:])
        read_sum+=count;n+=1
        if symbol in expected:
            require(symbol not in seen and expected[symbol]==(bases,count),'Raw gene count or length mismatch for '+symbol)
            seen.add(symbol)
    require(read_sum==total and len(seen)==len(expected),'Sample assigned totals or target identities differ')
    return n,len(seen)


def review(folder):
    assay_path=RESULTS/'ccne2_medium_release_external_score.json.gz'
    assay=read_json(assay_path)
    names=assay['target_identities']
    matrix=folder/'GSE173509_GEO_raw_counts.txt.gz'
    original=folder/'GSE173509_RAW.tar'
    require(sha(matrix)==assay['matrix_sha256'] and sha(original)=='36d6f8b49afed8933583213a30c2af957365e3690be65bf14c2d0eaa7a332916',
            'Deposited feature-count source changed')
    metadata=read_json(folder/'samples.json')
    with gzip.open(matrix,'rt') as stream:
        reader=csv.reader(stream,delimiter='\t')
        titles=next(reader)[2:]
        labels=[];lengths=[];rows=[]
        for r in reader:
            labels.append(r[0]);lengths.append(int(r[1]));rows.append([int(v) for v in r[2:]])
    counts=np.array(rows)
    lookup={g:labels.index(symbol) for g,(_,symbol) in names.items()}
    require(all(labels.count(symbol)==1 for _,symbol in names.values()),'Ambiguous source transcript')
    totals=counts.sum(axis=0)
    members={}
    with tarfile.open(original) as archive:
        for entry in archive:
            ident=re.fullmatch(r'(GSM\d+)_Sample\d+\.feature_counts\.txt\.gz',entry.name)
            require(ident is not None and entry.isfile(),'Unenrolled featureCounts asset')
            specimen,=[s for s in metadata if s['id']==ident[1]]
            i=titles.index(specimen['title'].removeprefix('MCF10A '))
            expected={labels[j]:(lengths[j],counts[j,i]) for j in lookup.values()}
            with TextIOWrapper(gzip.GzipFile(fileobj=archive.extractfile(entry))) as stream:
                rows_seen,checked=compare_file(stream,expected,totals[i])
            members[ident[1]]=dict(column=i,rows=rows_seen,resolved_panel_matches=checked,assigned_counts=int(totals[i]))
    require(len(members)==len(titles)==31,'Incomplete feature-count sample set')
    positive=counts[counts.min(axis=1)>0]
    logs=np.log(positive)
    factors=np.exp(np.median(logs-logs.mean(axis=1)[:,None],axis=0))
    np.testing.assert_allclose(factors,assay['factors']['median_ratio'],rtol=1e-12,atol=0.)
    normalized=counts/factors
    rosters=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    clocks={'release':[3,6,9,12,15,24],'inhibition':[9,12,15,24]}
    native=read_json(RESULTS/'ccne2_medium_release_native_tight.json.gz')
    stock=native['concentration_nM']['60']
    def samples(hour,arm):
        return [i for i,v in enumerate(titles) if re.fullmatch(f'replicate[123]-{hour}h'+(' '+arm if arm else ''),v)]
    metrics={}
    for context,hours in clocks.items():
        controls=[samples(0,'') if context=='release' else samples(h,'DMSO') for h in hours]
        treated=[samples(h,'DMSO' if context=='release' else 'CDK4/6i') for h in hours]
        included=sorted({i for group in controls+treated for i in group})
        for group,genes in [('all',rosters['target_ids']),('persistent',rosters['repeat_misses'])]:
            eligible=[g for g in genes if g in lookup and counts[lookup[g],included].min()>=10]
            loss={'native':[],'constant':[]}
            for g in eligible:
                observed=[np.log2(normalized[lookup[g],t].mean()/normalized[lookup[g],c].mean()) for t,c in zip(treated,controls)]
                predicted=[np.log2(stock['1.0' if context=='release' else '0.1'][g][native['hours'].index(h)]/
                                   stock['1.0'][g][0 if context=='release' else native['hours'].index(h)]) for h in hours]
                loss['native'].append(float(np.mean(np.abs(np.subtract(predicted,observed)))))
                loss['constant'].append(float(np.mean(np.abs(observed))))
            key=f'60h_{context}_'+('1.0' if context=='release' else '0.1')
            summaries=assay['summaries'][key]['median_ratio'][group]['pooled']
            for arm,values in loss.items():
                require(len(values)==summaries[arm]['n'] and isclose(float(np.mean(values)),summaries[arm]['mae'],abs_tol=1e-10),
                        'Independent count-based error disagrees')
            metrics[context+'_'+group]={arm:float(np.mean(v)) for arm,v in loss.items()}
    return dict(source_sha256={p.name:sha(p) for p in (matrix,original,assay_path)},assigned_sample_counts=members,
                resolved_targets=len(names),normalized_genes=len(positive),metrics=metrics,script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('directory',type=Path)
    save(RESULTS/'ccne2_medium_release_featurecount_review.json.gz',review(cli.parse_args().directory))
