"""Use a transferred stock's early screen to weight prior condition-specific measurements."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from fitness_condition_transfer import BROAD_LIB,BROAD_TIME,SANGER_LIB,SANGER_TIME,file_from_release,mixture_weight
from organoid_trplet import digest

STUDY='2026-12-05-fitness-clone-transfer'
PRIOR='2026-12-05-fitness-condition-transfer'
EARLY='AlternateCellLineGeneScore_Sanger.csv'
LIB_FILES=['AlternateLibraryAndCellLineGeneScore_Sanger.csv','AlternateLibraryAndLineGeneScore_Sanger.csv']
CONDITIONS=('KY21','Avana14','Avana21')


def reference_weights(profiles, observed):
    n=len(profiles);start=np.ones(n)/n
    if not np.isfinite(profiles).all() or not np.isfinite(observed).all():raise ValueError('References and early measurements must be finite')
    def loss(w):
        difference=w@profiles-observed
        return np.abs(difference).mean(),profiles@np.sign(difference)/len(difference)
    sol=minimize(loss,start,jac=True,method='SLSQP',bounds=[(0,1)]*n,
                 constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],
                 options={'ftol':1e-12,'maxiter':200})
    if not sol.success:raise ValueError('Early reference fit failed: '+sol.message)
    w=np.clip(sol.x,0,1);return w/w.sum()


def pilot_panel(genes,early):
    spread=early.std(0);bins=np.searchsorted(np.quantile(spread,[.25,.5,.75]),spread)
    def stable(i):return hashlib.sha256(('clone-transfer-v1/'+genes[i]).encode()).hexdigest()
    groups=[sorted(np.flatnonzero(bins==k),key=stable) for k in range(4)]
    if min(map(len,groups))<16:raise ValueError('Insufficient calibration genes per quartile')
    return np.array(sorted(i for entries in groups for i in entries[:16]))


def error_weight(x,y):
    return mixture_weight(np.zeros_like(x),x,y)


def historical(root):
    old=root/'analyses/2026-11-30-fitness-transfer';sources=root/'source-archives'/PRIOR
    b=pd.read_csv(old/'broad.csv',index_col='gene');s=pd.read_csv(old/'sanger.csv',index_col='gene');profiles=[]
    for cell in ('HT-29','JIMT-1'):
        k=pd.read_csv(sources/BROAD_LIB,index_col='gene');a=pd.read_csv(sources/BROAD_TIME,index_col='gene')
        profiles.append(pd.concat([k[f'{cell}_KYD14_Broad'],k[f'{cell}_KYD21_Broad'],a[f'{cell}_AvanaD14_Broad'],b[cell]],axis=1))
    k=pd.read_csv(sources/SANGER_TIME,index_col='gene');a=pd.read_csv(sources/SANGER_LIB,index_col='gene')
    profiles.append(pd.concat([k['HT-29_KYD14_Sanger_SangerSource'],k['HT-29_KYD21_Sanger_SangerSource'],a['HT-29_AvanaD14_Sanger_SangerSource'],a['HT-29_AvanaD21_Sanger_SangerSource']],axis=1))
    idx=profiles[0].dropna().index
    for p in profiles[1:]:idx=idx.intersection(p.dropna().index)
    static=s.drop(columns=['HT-29','JIMT-1']).median(axis=1);idx=idx.intersection(static.dropna().index).sort_values()
    return idx.to_numpy(str),np.stack([p.loc[idx].to_numpy().T for p in profiles]),static.loc[idx].to_numpy()


def select_panel(root):
    dest=root/'analyses'/STUDY;dest.mkdir(parents=True,exist_ok=True)
    genes,profiles,_=historical(root);selected=genes[pilot_panel(genes,profiles[:,0])].tolist()
    panel=dest/'panel.json'
    if panel.exists():
        if json.loads(panel.read_text())['genes']!=selected:raise ValueError('Previously selected panel changed')
        return
    panel.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),genes=selected,available=len(genes)),indent=2)+'\n')


def freeze(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/PRIOR
    if (study/'seal.json').exists():raise FileExistsError('Clone predictions already sealed')
    panel_path=study/'panel.json';panel=json.loads(panel_path.read_text())['genes'];genes,profiles,static=historical(root)
    selected=np.isin(genes,panel)
    if selected.sum()!=64:raise ValueError('Calibration panel incomplete')
    early=profiles[:,0];label='HT-29_KYD14_Sanger_BroadSource'
    measured=pd.read_csv(file_from_release(source,EARLY),index_col='gene',usecols=['gene',label])[label].reindex(genes).to_numpy()
    valid=np.isfinite(measured)
    if not valid[selected].all():raise ValueError('Missing pilot genes')
    estimates={}; settings={};rows=[]
    for budget,mask in [('full',valid),('pilot64',selected)]:
        w=reference_weights(early[:,mask],measured[mask]);nearest=np.argmin(abs(early[:,mask]-measured[mask]).mean(1));settings[budget]={'weights':w.tolist(),'genes':int(mask.sum())}
        # A scale-plus-shift fit measures whether subject-wide assay severity is sufficient.
        reference_mean=early.mean(0);x=reference_mean[mask];y=measured[mask]
        def fit_affine(p):return np.abs(p[0]+p[1]*x-y).mean()
        affine=minimize(fit_affine,[0,1],method='Powell',bounds=[(-2,2),(0,3)])
        for c,condition in enumerate(CONDITIONS,1):
            target=profiles[:,c];weighted=w@target
            bank={'early_weighted':weighted,'broad_ht29':target[0],'broad_jimt1':target[1],
                  'sanger_ht29':target[2],'static':static,'equal':target.mean(0),'nearest':target[nearest],
                  'affine_equal':affine.x[0]+affine.x[1]*target.mean(0)}
            if budget=='full':
                dx=[];dy=[]
                for i in range(len(profiles)):
                    other=np.arange(len(profiles))!=i;loo=reference_weights(early[other],early[i])
                    dx.extend(early[i]-loo@early[other]);dy.extend(target[i]-loo@target[other])
                coef=error_weight(np.asarray(dx),np.asarray(dy));settings[budget][condition]=float(coef)
                residual=measured-w@early
                bank['learned_residual']=weighted+coef*residual
                bank['early_screen']=measured
                for strength in (.25,.5,.75,1.):bank['residual_'+str(strength)]=weighted+strength*residual
                for j,name in enumerate(('broad_ht29','broad_jimt1','sanger_ht29')):
                    bank['early_plus_change_'+name]=measured+target[j]-early[j]
            for method,forecast in bank.items():
                rows.append([budget,condition,method]);estimates[len(rows)-1]=forecast[valid & ~selected]
    path=study/'forecasts.npz';np.savez_compressed(path,genes=genes[valid & ~selected],rows=np.array(rows),predictions=np.stack(list(estimates.values())).astype('f4'),early=measured[valid & ~selected])
    seal=dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=digest(path),panel_sha256=digest(panel_path),prior_sha256=digest(root/'analyses'/PRIOR/'scores.json'),
        public_early_file_sha256=digest(source/EARLY),input_column=label,settings=settings,scored_genes=int((valid & ~selected).sum()))
    (study/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def score(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/PRIOR;seal=json.loads((study/'seal.json').read_text());path=study/'forecasts.npz'
    if digest(path)!=seal['forecast_sha256']:raise ValueError('Changed frozen predictions')
    outcomes=[(EARLY,'KY21')]+[(name,c) for name in LIB_FILES for c in ('Avana14','Avana21')]
    report={};observed={};hashes={}
    mapping=root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz'
    chrom=pd.read_csv(mapping,sep='\t',usecols=['Symbol','chromosome'],dtype=str);chrom=chrom[~chrom.Symbol.duplicated(keep=False)].set_index('Symbol').chromosome
    with np.load(path) as bank:
        genes,rows,pred,early=(bank[key] for key in ('genes','rows','predictions','early'));chrom=chrom.reindex(genes).fillna('').to_numpy()
        for filename,condition in outcomes:
            repo=file_from_release(source,filename);hashes[filename]=digest(repo);library,day=('KY',21) if condition=='KY21' else ('Avana',int(condition[-2:]))
            col=f'HT-29_{library}D{day}_Sanger_BroadSource';truth=pd.read_csv(repo,index_col='gene',usecols=['gene',col])[col].reindex(genes).to_numpy()
            observed[(filename,condition)]=truth;ok=np.isfinite(truth);sizes=int(ok.sum())
            for budget in ('full','pilot64'):
                group=(rows[:,0]==budget)&(rows[:,1]==condition);stats={};loo={}
                for name,p in zip(rows[group,2],pred[group].astype(float)):
                    err=abs(truth-p);d=p[ok]-early[ok];rho=spearmanr(d,truth[ok]-early[ok]).statistic if np.ptp(d)>2e-6 else 0.
                    stats[name]={'mae':float(err[ok].mean()),'change_spearman':float(rho)}
                    loo[name]=np.array([np.mean(err[ok & (chrom!=str(i))]) for i in range(1,23)])
                main='learned_residual' if budget=='full' else 'early_weighted';rivals=[n for n in stats if n!=main];closest=min(rivals,key=lambda n:stats[n]['mae'])
                gains=np.min([loo[n] for n in rivals],axis=0)-loo[main]
                report['/'.join((budget,filename,condition))]=dict(n=sizes,methods=stats,primary=main,closest=closest,
                     gain=stats[closest]['mae']-stats[main]['mae'],leave_one_autosome_gain_range=[float(gains.min()),float(gains.max())])
    ambiguities={}
    for condition in ('Avana14','Avana21'):
        first,second=[observed[name,condition] for name in LIB_FILES];ok=np.isfinite(first)&np.isfinite(second)
        ambiguities[condition]=dict(shared=int(ok.sum()),mean_absolute_discrepancy=float(abs(first[ok]-second[ok]).mean()),spearman=float(spearmanr(first[ok],second[ok]).statistic))
    (study/'scores.json').write_text(json.dumps(dict(seal=digest(study/'seal.json'),public_files=hashes,comparisons=report,ambiguous_source_agreement=ambiguities),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('stage',choices=['panel','freeze','score']);arg.add_argument('root',type=Path);a=arg.parse_args();{'panel':select_panel,'freeze':freeze,'score':score}[a.stage](a.root)
