"""Transfer measured time and library effects across human cell lines and labs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from organoid_trplet import digest

STUDY='2026-12-05-fitness-condition-transfer'
API='https://api.figshare.com/v2/articles/7970993/versions/1'
BROAD_LIB='AlternateLibraryGeneScore_Broad.csv'
BROAD_TIME='AlternateTimePointGeneScore_Broad.csv'
SANGER_LIB='AlternateLibraryGeneScore_Sanger.csv'
SANGER_TIME='AlternateTimePointGeneScore_Sanger.csv'
# File, held outcome column, cell, site, library and assay day.
CONDITIONS=[(BROAD_TIME,'JIMT-1_AvanaD14_Broad','JIMT-1','broad','Avana',14),
            (BROAD_LIB,'JIMT-1_KYD14_Broad','JIMT-1','broad','KY',14),
            (BROAD_LIB,'JIMT-1_KYD21_Broad','JIMT-1','broad','KY',21),
            (SANGER_LIB,'HT-29_AvanaD14_Sanger_SangerSource','HT-29','sanger','Avana',14),
            (SANGER_LIB,'HT-29_AvanaD21_Sanger_SangerSource','HT-29','sanger','Avana',21),
            (SANGER_TIME,'HT-29_KYD21_Sanger_SangerSource','HT-29','sanger','KY',21)]


def mixture_weight(start, end, observed):
    # The median of the per-gene optimal weights, weighted by the endpoint
    # separation, minimizes the sum of absolute errors along the segment.
    delta=end-start;ok=(delta!=0)&np.isfinite(delta)&np.isfinite(observed-start)
    if not ok.any():return .5
    ratio=(observed-start)[ok]/delta[ok];weights=np.abs(delta[ok]);order=np.argsort(ratio)
    k=np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)
    return float(np.clip(ratio[order[k]],0,1))


def condition_forecasts(a,b,training_condition,query_a,query_b,source_lab,library,day,conventional):
    weight=mixture_weight(a,b,training_condition);change=b-a
    residual=training_condition-(a+weight*change)
    mix=query_a+weight*(query_b-query_a)
    design=(int(source_lab=='sanger')+int(library=='KY')+int(day==14))/3
    local,ref=(query_a,a) if source_lab=='broad' else (query_b,b)
    control_a,control_b=conventional
    forecasts={'adapt_half':mix+.5*residual,'source_condition':training_condition,
        'standard_broad':query_a,'standard_sanger':query_b,'equal':.5*(query_a+query_b),
        'design_mix':query_a+design*(query_b-query_a),'fitted_mix':mix,
        'adapt_quarter':mix+.25*residual,'adapt_three_quarters':mix+.75*residual,'adapt_full':mix+residual,
        'source_change':local+training_condition-ref,'broad_plus_control_difference':query_a+control_b-control_a,
        'sanger_minus_control_difference':query_b+control_a-control_b,'static':control_a+weight*(control_b-control_a)}
    return forecasts


def metadata(folder):
    path=folder/'release.json'
    if not path.exists():
        with urllib.request.urlopen(API,timeout=30) as reply: release=json.load(reply)
        path.write_text(json.dumps({row['name']:row for row in release['files']},indent=2)+'\n')
    return json.loads(path.read_text())


def file_from_release(folder, filename):
    record=metadata(folder)[filename]; dest=folder/filename; expected=record['computed_md5']
    if not dest.exists():
        # Request the exact range. Some caches retain the earlier header-only response.
        req=urllib.request.Request(record['download_url']+'?full='+expected,
            headers={'Range':f"bytes=0-{record['size']-1}"})
        with urllib.request.urlopen(req,timeout=55) as resp: content=resp.read()
        if len(content)!=record['size'] or hashlib.md5(content).hexdigest()!=expected:
            raise ValueError('Public file differs from its release: '+filename)
        dest.write_bytes(content)
    elif hashlib.md5(dest.read_bytes()).hexdigest()!=expected:raise ValueError('Cached source changed')
    return dest


def check_source(frame):
    if frame.index.has_duplicates:raise ValueError('Duplicate gene names in a reference assay')
    return frame


def freeze(root):
    study=root/'analyses'/STUDY;src=root/'source-archives'/STUDY
    study.mkdir(parents=True,exist_ok=True);src.mkdir(parents=True,exist_ok=True)
    if (study/'seal.json').exists():raise FileExistsError('Condition predictions are already frozen')
    old=root/'analyses/2026-11-30-fitness-transfer';met=metadata(src);references={}
    for lab in ('broad','sanger'):
        f=old/(lab+'.csv'); official=met['GeneScores_'+lab.capitalize()+'.csv']
        if hashlib.md5(f.read_bytes()).hexdigest()!=official['computed_md5']:raise ValueError('Standard assay source differs: '+lab)
        references[lab]=check_source(pd.read_csv(f,index_col='gene'))
    dev=pd.concat([check_source(pd.read_csv(file_from_release(src,BROAD_TIME),usecols=['gene','HT-29_AvanaD14_Broad'],index_col='gene')),
                   check_source(pd.read_csv(file_from_release(src,BROAD_LIB),usecols=['gene','HT-29_KYD14_Broad','HT-29_KYD21_Broad'],index_col='gene'))],axis=1)
    a,b=references['broad'],references['sanger'];other=sorted((set(a.columns)&set(b.columns))-{'HT-29','JIMT-1'})
    # Restrict the gene axis using development data and the two standard input profiles only.
    idx=dev.dropna().index.intersection(a.dropna().index).intersection(b.dropna().index).sort_values()
    dev=dev.loc[idx];a=a.loc[idx];b=b.loc[idx]; ref_a=a['HT-29'].to_numpy();ref_b=b['HT-29'].to_numpy()
    centers=(a[other].median(axis=1).to_numpy(),b[other].median(axis=1).to_numpy());pred=[];weights={}
    for _,label,cell,lab,library,day in CONDITIONS:
        train=ref_a if (library,day)==('Avana',21) else dev[f'HT-29_{library}D{day}_Broad'].to_numpy()
        weights[label]=mixture_weight(ref_a,ref_b,train)
        forecasts=condition_forecasts(ref_a,ref_b,train,a[cell].to_numpy(),b[cell].to_numpy(),lab,library,day,centers)
        pred.append(np.stack(list(forecasts.values())))
    dest=study/'forecasts.npz';np.savez_compressed(dest,genes=idx.to_numpy(str),conditions=[c[1] for c in CONDITIONS],
        methods=list(forecasts),scores=np.stack(pred).astype('f4'))
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=digest(dest),genes=len(idx),paired_reference_cells=len(other),
        published_source_md5={n:met[n]['computed_md5'] for n in ('GeneScores_Broad.csv','GeneScores_Sanger.csv',BROAD_TIME,BROAD_LIB,SANGER_TIME,SANGER_LIB)},
        fit_columns=dev.columns.to_list(),weights=weights,receiving_columns=[c[1] for c in CONDITIONS],
        project_had_previous_standard_assays=True,receiving_sanger_files_opened_for_fit=False)
    (study/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def score(root):
    study=root/'analyses'/STUDY;src=root/'source-archives'/STUDY;path=study/'forecasts.npz';seal=json.loads((study/'seal.json').read_text())
    if digest(path)!=seal['forecast_sha256']:raise ValueError('Forecast matrix changed')
    mapping=root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz'
    chrom=pd.read_csv(mapping,sep='\t',usecols=['Symbol','chromosome'],dtype=str);chrom=chrom[~chrom.Symbol.duplicated(keep=False)].set_index('Symbol').chromosome
    details={};summary={};raw_hashes={}
    with np.load(path) as bank:
        genes=bank['genes']; chromosomes=chrom.reindex(genes).fillna('').to_numpy();names=bank['methods'].tolist();pred=bank['scores']
        for i,(file,label,cell,lab,library,day) in enumerate(CONDITIONS):
            source=file_from_release(src,file);raw_hashes[file]=digest(source)
            observed=check_source(pd.read_csv(source,index_col='gene',usecols=['gene',label]))[label].reindex(genes).to_numpy()
            ref=pred[i,names.index('standard_'+lab)].astype(float);ok=np.isfinite(observed)
            if ok.sum()<1000:raise ValueError('Insufficient common measured targets')
            methods={};loo={}
            for name,forecast in zip(names,pred[i].astype(float)):
                delta=forecast[ok]-ref[ok]
                corr=spearmanr(delta,observed[ok]-ref[ok]).statistic if np.ptp(delta)>1e-12 else 0.
                err=abs(forecast-observed);methods[name]={'mae':float(err[ok].mean()),'change_spearman':float(corr)}
                loo[name]=[float(err[ok&(chromosomes!=str(n))].mean()) for n in range(1,23)]
            details[label]=dict(site=lab,cell=cell,genes=int(ok.sum()),methods=methods,leave_one_autosome_mae=loo)
        for lab in ('broad','sanger'):
            ds=[d for d in details.values() if d['site']==lab];metrics={name:{k:float(np.mean([d['methods'][name][k] for d in ds])) for k in ('mae','change_spearman')} for name in names}
            rank=sorted(metrics,key=lambda n:metrics[n]['mae']);best=min((n for n in names if n!='adapt_half'),key=lambda n:metrics[n]['mae'])
            arrays={n:np.mean([d['leave_one_autosome_mae'][n] for d in ds],axis=0) for n in names}
            gain=np.min([v for n,v in arrays.items() if n!='adapt_half'],axis=0)-arrays['adapt_half']
            summary[lab]=dict(metrics=metrics,mae_order=rank,best_rival=best,primary_panel_gain=metrics[best]['mae']-metrics['adapt_half']['mae'],leave_one_autosome_gain_range=[float(gain.min()),float(gain.max())])
        rep='HT-29_KYD14_Sanger_SangerSource';source=file_from_release(src,SANGER_TIME)
        measured=check_source(pd.read_csv(source,index_col='gene',usecols=['gene',rep]))[rep].reindex(genes).to_numpy();ref=pred[-1,names.index('standard_sanger')]
        ok=np.isfinite(measured); repeat=dict(genes=int(ok.sum()),mae=float(np.mean(abs(measured[ok]-ref[ok]))),spearman=float(spearmanr(measured[ok],ref[ok]).statistic))
    (study/'scores.json').write_text(json.dumps(dict(forecasts=seal['forecast_sha256'],sources=raw_hashes,sites=summary,conditions=details,same_condition_reference=repeat),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['freeze','score']);parser.add_argument('root',type=Path)
    args=parser.parse_args();(freeze if args.action=='freeze' else score)(args.root)
