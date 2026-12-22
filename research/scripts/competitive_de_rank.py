"""Freeze H1 DE priorities and physical response profiles using TRAIN150 outcomes and KOLF inputs."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from competitive_crispri import dump
from competitive_luan import index

METHODS=('prior','neighbors','kernel','kernel_donor')


def render(priority,direction,quantiles,control):
    # Convert empirical, ordered absolute fold changes into physical single-cell log means.
    ranks=np.argsort(np.argsort(priority,axis=1,kind='stable'),axis=1,kind='stable')
    magnitude=np.take_along_axis(quantiles,ranks,axis=1)
    return np.log1p(np.expm1(control)[None,:]*np.exp2(np.sign(direction)*magnitude)).astype(np.float32)


def abundance_bins(control):
    control=np.asarray(control)
    positive=control[control>0]
    if not positive.size:return np.zeros(len(control),dtype=int)
    boundaries=np.quantile(positive,np.arange(1,10)/10)
    return np.where(control>0,1+np.searchsorted(boundaries,control,side='right'),0)


def model(donor,training,query,train_logfc,significant,control,abundance=False):
    train=np.asarray(donor[training],float);test=np.asarray(donor[query],float)
    with np.errstate(invalid='ignore'):
        count=np.isfinite(train).sum(axis=0)
        center=np.divide(np.nansum(train,axis=0),count,out=np.zeros(train.shape[1]),where=count>0)
    def normalized(x):
        x=np.nan_to_num(x-center)
        norm=np.linalg.norm(x,axis=1,keepdims=True)
        return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)
    a=normalized(train);b=normalized(test)
    train_kernel=a@a.T; cross=b@a.T
    # Eight nearest available donor profiles estimate a positive mixture of TRAIN quantile curves.
    supported=np.linalg.norm(a,axis=1)>0
    neighbors=np.zeros_like(cross)
    for i,row in enumerate(cross):
        if np.any(b[i]) and supported.any():
            selected=np.flatnonzero(supported)[np.argsort(row[supported],kind='stable')[-8:]]
            w=np.maximum(0,row[selected])
            neighbors[i,selected]=w/w.sum() if w.sum()>0 else 1./len(selected)
        else:neighbors[i]=1./len(train)
    frequency=np.mean(significant,axis=0)
    prior=np.broadcast_to(frequency,(len(query),len(control))).copy()
    ridge=np.linalg.solve(train_kernel+.3*np.eye(len(training)),cross.T).T
    kernel=prior+ridge@(significant-frequency)
    nearest=neighbors@significant
    # The absolute donor values and H1-trained kernel are used only as priorities.
    # For a completely unsupported perturbation, each method falls back to the H1 gene prior.
    centered_abs=np.abs(np.nan_to_num(test-center))
    combined=.5*(rankdata(kernel,axis=1)+rankdata(centered_abs,axis=1))
    absent=~np.isfinite(test).any(axis=1)
    combined[absent]=rankdata(prior[absent],axis=1) if absent.any() else combined[absent]
    priority=dict(prior=prior,neighbors=nearest,kernel=kernel,kernel_donor=combined)
    # Estimate the donor-to-H1 sign law from TRAIN, with a pooled eight-observation slope prior.
    xc=np.nan_to_num(train-center)
    ymean=np.mean(train_logfc,axis=0);centered_y=train_logfc-ymean
    var=np.sum(xc*xc,axis=0); pooled=np.sum(xc*centered_y)/max(float(var.sum()),1.e-12)
    penalty=8*np.maximum(np.mean(xc*xc,axis=0),1.e-5)
    slopes=(np.sum(xc*centered_y,axis=0)+penalty*pooled)/(var+penalty)
    signed=ymean+.5*(ridge@centered_y+np.nan_to_num(test-center)*slopes)
    empirical=np.sort(np.abs(train_logfc),axis=1)
    quantiles=.7*(neighbors@empirical)+.3*empirical.mean(axis=0)
    forecasts={k:render(v,signed,quantiles,control) for k,v in priority.items()}
    if abundance:
        # Restrict the empirical fold distribution to genes with comparable control abundance.
        # Fold changes of rarely detected RNAs have a different dynamic range from abundant RNAs.
        strata=abundance_bins(control)
        stratified=np.zeros_like(forecasts['kernel'])
        for label in np.unique(strata):
            mask=strata==label
            local=np.sort(np.abs(train_logfc[:,mask]),axis=1)
            empirical_local=.7*(neighbors@local)+.3*local.mean(axis=0)
            stratified[:,mask]=render(kernel[:,mask],signed[:,mask],empirical_local,control[mask])
        forecasts['kernel_abundance']=stratified
    return priority,forecasts


def split_names(raw,part):
    with (raw/('pert_counts_'+part+'.csv')).open() as f:return sorted(r['target_gene'] for r in csv.DictReader(f))


def freeze(raw,training_file,bank_file,receipt):
    parts={s:split_names(raw,s) for s in ('Training','Validation','Test')}
    if [len(parts[k]) for k in parts]!=[150,50,100] or len(set(sum(parts.values(),[])))!=300:
        raise ValueError('Original 150/50/100 H1 identities required')
    with np.load(training_file,allow_pickle=False) as measured,np.load(raw/'nour.npz',allow_pickle=False) as source:
        train=parts['Training'];genes=measured['genes'].tolist()
        if measured['targets'].tolist()!=train:raise ValueError('TRAIN outcomes do not match the registered training identities')
        full=sum(parts.values(),[])
        ix=np.ix_(index(source['targets'],full),index(source['genes'],genes))
        donor=source['effect'][ix].astype(float)
        # A literal target coordinate can indicate the intended intervention by construction.
        # Hide this coordinate in the external signature before building target similarity.
        lookup={g:i for i,g in enumerate(genes)}
        for i,t in enumerate(full):
            if t in lookup:donor[i,lookup[t]]=np.nan
        priority,means=model(donor,np.arange(150),np.arange(150,300),np.log2(measured['fc'].astype(float)),
                             measured['significant'],measured['control'].astype(float))
        bank={'genes':np.asarray(genes),'control':measured['control'],'validation_targets':np.asarray(parts['Validation']),
              'test_targets':np.asarray(parts['Test'])}
        for k in METHODS:
            for name,sl in [('validation',slice(0,50)),('test',slice(50,None))]:
                bank[name+'_rank_'+k]=priority[k][sl].astype(np.float32)
                bank[name+'_mean_'+k]=means[k][sl]
    np.savez_compressed(bank_file,**bank)
    dump(receipt,dict(training_sha256=sha256(training_file.read_bytes()).hexdigest(),donor_sha256=sha256((raw/'nour.npz').read_bytes()).hexdigest(),
                      split_sha256={k:sha256((raw/('pert_counts_'+k+'.csv')).read_bytes()).hexdigest() for k in parts},
                      methods=list(METHODS),train=150,validation=50,test=100,
                      arrays={k:sha256(v.tobytes()).hexdigest() for k,v in bank.items()},no_receiving_split_outcomes_read=True))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','training','bank','receipt'):cli.add_argument(k,type=Path)
    a=cli.parse_args();freeze(a.raw,a.training,a.bank,a.receipt)
