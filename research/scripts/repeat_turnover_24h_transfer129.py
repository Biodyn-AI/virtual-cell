"""Freeze source-only 24-hour protein forecasts and held gene rosters without decoding either receiver."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from repeat_p21_probability109_issue import checked
from repeat_turnover_16h_atlas115_issue import historical_design
from repeat_turnover_16h_atlas115_source import GROWING,LABS
from repeat_turnover_16h_marginal import match_distribution
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import ARCHIVE
from repeat_turnover_sparse_source import save_json,save_npz
from repeat_turnover_timed import summarize_genes


FAMILY='2026-12-08-repeat-protein-24h-transfer129'
ENGINES=('tabicl','tabdpt','kumo_medium','kumo_large')


def source_panels(ids,receivers):
    panels={}
    for site,(query,calibration) in receivers.items():
        if set(query)&set(calibration) or len(query)!=len(set(query)):raise ValueError('Nonexclusive receiver identities')
        panels[site]=ids[np.isin(ids,query)]
    panels['common']=ids[np.isin(ids,panels['cambridge'])&np.isin(ids,panels['nagoya'])]
    return panels


def donor_design(late,training,exclude=None):
    v=np.asarray(late).copy()
    if exclude is not None:v[:,exclude]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        growing=np.nanmedian(v[:,:len(GROWING)],axis=1);pooled=np.nanmedian(v,axis=1)
        fallback=np.where(np.isfinite(growing),growing,np.where(np.isfinite(pooled),pooled,np.nanmedian(v[training])))
        field={k:np.where(np.isfinite(v[:,j]),v[:,j],fallback) for j,k in enumerate(LABS)}
        for k,raw in [('growing',v[:,:len(GROWING)]),('pooled',v)]:
            for name,fn in [('mean',np.nanmean),('median',np.nanmedian)]:
                values=fn(raw,axis=1);field[k+'_'+name]=np.where(np.isfinite(values),values,fallback)
    matrix=np.column_stack([*[field[k] for k in LABS],np.isfinite(v).astype(float),field['growing_median'],field['pooled_median']])
    if not np.isfinite(matrix).all():raise ValueError('No historical fallback')
    return field,matrix


def prepare(studies,repo):
    base=studies/'2026-12-08-repeat-protein-16h-transfer';dst=studies/FAMILY;dst.mkdir(exist_ok=True)
    spec=repo/'docs/repeat_turnover_24h_transfer129_plan.md';reg=digest(spec)
    if not (dst/'registration.md').exists():(dst/'registration.md').write_bytes(spec.read_bytes())
    checked(dst/'registration.md',reg)
    original=studies/'2026-12-08-repeat-arrested-rate-turnover';legacy=studies/'2026-12-07-repeat-turnover-cambridge-nagoya'
    if any((root/name).exists() for root in (original,legacy) for name in ('outcomes','cambridge_truth.npz','nagoya_truth.npz','results.json')):
        raise ValueError('A receiving outcome has already appeared before issuance')
    curves=base/'rank_marginal/field.npz';m=json.loads((base/'rank_marginal/issued.json').read_text());checked(curves,m['field'])
    with np.load(curves) as b:ids,names,values=b['ids'],b['names'].tolist(),b['values']
    if values.shape!=(1024,88) or names[0]!='matched/nominee':raise ValueError('Different development rule')
    roster={};sources={}
    for site in ('cambridge','nagoya'):
        file=original/'originals'/(site+'_raw_direct_packet.npz');metadata=json.loads(file.with_suffix('.json').read_text());checked(file,metadata['packet'])
        with np.load(file) as b:roster[site]=(b['ids'],b['train_ids'])
        sources[str(file)]=metadata['packet']
    panels=source_panels(ids,roster)
    if {k:len(v) for k,v in panels.items()}!={'cambridge':596,'nagoya':649,'common':549}:raise ValueError('Different prequalified roster')
    save_npz(dst/'panels.npz',panels)
    archive=json.loads((base/'atlas.json').read_text());atlas=checked(base/'atlas.npz',archive['project']);sources[str(atlas)]=digest(atlas)
    with np.load(atlas) as b:all_ids,raw,linear,exact,arrested=(b[k] for k in ('ids','geometric','linear','munich_measured','arrested_hourly'))
    all_set=set(all_ids);symbols=json.loads((base/'gene_identifiers.json').read_text())['symbols'];projection={};experiments={**ARCHIVE,'padova':('2026-12-07-repeat-turnover-multichemistry',7.5)}
    for lab,(directory,hour) in experiments.items():
        p=studies/directory/(lab+'_local.npz');t=studies/directory/(lab+'_truth.npz')
        for file in (p,t):checked(file,archive['sources'][str(file)]);sources[str(file)]=digest(file)
        with np.load(p) as early,np.load(t) as late:panel=summarize_genes(early,hour,late)
        record=defaultdict(list)
        for key,row in zip(panel['gene'],panel['late_physical'],strict=True):
            mapped=key if key in all_set else (symbols.get(str(key).upper()) or [])
            if isinstance(mapped,list):mapped=mapped[0] if len(mapped)==1 else None
            valid=row[np.isfinite(row)&(row>=0)&(row<=1)]
            if mapped in all_set and len(valid):record[mapped].append(float(np.median(valid)))
        projection[lab]={k:float(np.median(w)) for k,w in record.items()}
    late=np.full((len(all_ids),len(LABS)),np.nan)
    for j,k in enumerate(LABS):
        for i,g in enumerate(all_ids):
            probes=[projection[l][g] for l in (('bcell','monocyte') if k=='heidelberg' else (k,)) if g in projection[l]]
            if probes:late[i,j]=np.median(probes)
    positions={g:i for i,g in enumerate(all_ids)};primary=np.array([positions[g] for g in ids]);training=~np.isin(all_ids,ids)
    field,supp=donor_design(late,training);_,historic,_=historical_design(raw,linear,exact,arrested)
    q=np.column_stack([historic,supp])[primary];base_q=field['growing_median'][primary]
    reference=np.clip(values[:,names.index('public/direct/tabicl/mean')],0,1)**1.5
    controls={'candidate':np.clip(values[:,0],0,1)**1.5}
    controls.update({'clock/'+key:np.clip(values[:,i],0,1)**1.5 for i,key in enumerate(names) if i})
    controls.update({'unconverted/nominee':values[:,names.index('nominee')],'unconverted/public_mean':values[:,names.index('public/direct/tabicl/mean')],'constant':np.full(len(ids),.5)})
    direct={k:v[primary] for k,v in field.items()};direct['arrested']=np.where(np.isfinite(arrested[primary]),np.exp(-24*arrested[primary]),base_q)
    for name,pred in direct.items():
        controls['native/'+name]=np.clip(pred,0,1);controls['matched/native/'+name]=match_distribution(pred,reference)
    train,yy,base_t,labels=[],[],[],[];counts=[np.flatnonzero(training&np.isfinite(late[:,j])&np.isfinite(np.delete(late[:,:len(GROWING)],j,axis=1)).any(1)) for j in range(len(GROWING))]
    n=min(256,*(len(rows) for rows in counts))
    for j,k in enumerate(GROWING):
        indices=sorted(counts[j],key=lambda i:sha256(('F115/train/'+k+'|'+all_ids[i]).encode()).digest())[:n]
        _,x16,_=historical_design(raw,linear,exact,arrested,j);source,x24=donor_design(late,training,j)
        train.append(np.column_stack([x16,x24])[indices]);yy.append(late[indices,j]);base_t.append(source['growing_median'][indices]);labels.extend([k+'|'+all_ids[i] for i in indices])
    if len(set(labels))!=len(labels) or set(ids)&{g.split('|',1)[1] for g in labels}:raise ValueError('Historical fitting genes overlap the forecast panel')
    stage=dst/'originals';stage.mkdir(exist_ok=True);cases={}
    for role,targets in [('direct',np.concatenate(yy)),('residual',np.concatenate(yy)-np.concatenate(base_t))]:
        packet=stage/(role+'_packet.npz');save_npz(packet,dict(ids=ids,train_ids=np.array(labels),x=np.concatenate(train),y=targets,q=q));cases[role]=digest(packet)
        save_json(packet.with_suffix('.json'),dict(packet=cases[role],registration=reg,family='129',engines=list(ENGINES),held_protein_outcomes=0))
    save_json(stage/'source_packets.json',dict(families={'129':dst.name},cases=cases,engines=list(ENGINES)))
    file=dst/'fixed.npz';save_npz(file,dict(ids=ids,names=np.array(list(controls)),values=np.column_stack(list(controls.values())),reference=reference,baseline=base_q))
    save_json(dst/'source.json',dict(plan=reg,atlas=archive['project'],sources=sources,past_marginal=m['field'],
              rosters=digest(dst/'panels.npz'),field=digest(file),cases=cases,rows_per_lab=n,receiving_numeric_values_read=0))


if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
