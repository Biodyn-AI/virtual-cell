"""Identify TrPLet forecasts whose selected RNA inputs were filled by a development median."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from organoid_trplet import at_threshold,digest,strengths


def audit(source,query_info,dest):
    old=json.loads(query_info.read_text())
    counts={}
    with np.load(source) as b:
        x,y,names,genes,registry,ok,clean=(b[k] for k in ('x','y','features','target','estimator','supported','clean'))
    missing=np.isin(names,old['unmapped'])
    for variant,rows in [('canonical',np.ones(len(x),bool)),('scrubbed',clean)]:
        a=StandardScaler().fit_transform(x[rows]);length=np.linalg.norm(a-a.mean(0),axis=0)
        by_feature={g:0 for g in names[missing]};by_size={};n_targets=0;least=[]
        targets=np.flatnonzero(ok)
        for start in range(0,len(targets),50):
            ix=targets[start:start+50];scores=strengths(a,y[np.ix_(rows,ix)],length)
            for i,j in enumerate(ix):
                size=int(registry[j].split('_')[0][1:]);selected=at_threshold(scores[:,i],size)
                affected=names[selected[missing[selected]]]
                entry=by_size.setdefault(str(size),{'targets':0,'affected':0})
                entry['targets']+=1
                if len(affected):
                    n_targets+=1;entry['affected']+=1
                    for g in affected:by_feature[g]+=1
                    if size<=100:least.append(dict(target=genes[j],requested_features=size,imputed=affected.tolist()))
        counts[variant]=dict(supported_targets=len(targets),targets_using_imputed_features=n_targets,
                             by_imputed_gene=by_feature,by_selected_count=by_size,affected_small_models=least)
    summary=dict(source_sha256=digest(source),imputed_features=names[missing].tolist(),models=counts)
    dest.write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('source','query_info','dest'):a.add_argument(n,type=Path)
    opt=a.parse_args();audit(opt.source,opt.query_info,opt.dest)
