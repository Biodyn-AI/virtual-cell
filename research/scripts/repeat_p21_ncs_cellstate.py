"""Diagnose the cross-laboratory p53-input contrast using previously measured early states."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_ncs_source import harvard_panel
from repeat_p21_ncs_score import NATIVE,ABLATE,PLOTTED,PRIMARY_H,MN,all_scales,paired_contrast
from repeat_p53_nuclear import score_groups
from repeat_p53_nutlin_score import summarize_fields
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def geminin_strata(g,exposure):
    centered=g-g.min(axis=1)[:,None];span=centered[:,:exposure+1].max(axis=1)
    ratio=np.divide(centered,span[:,None],out=np.zeros_like(g),where=span[:,None]>0)
    return ratio[:,exposure]>np.exp(-1.73),ratio[:,-1]>np.exp(-1.73)


def split_growth(z,fields):
    gain=z[:,10]-z[:,4];above=np.zeros(len(z),bool)
    for f in np.unique(fields):
        rows=fields==f;above[rows]=gain[rows]>np.median(gain[rows])
    return above


def evaluate(names,scaled,raw,fields,cells,mask,issue_n):
    if not mask.any():return dict(issued=issue_n,observed=0)
    labels,s=score_groups(scaled[mask],fields[mask],cells[mask]);_,r=score_groups(raw[mask],fields[mask],cells[mask]);v=summarize_fields(names,'coupled_0.5h',s,r,labels);v.update(issued=issue_n,observed=int(sum(mask)),fields=labels.tolist(),
               paired={n:paired_contrast(s,names,on,off) for n,on,off in [('native',NATIVE,ABLATE),('project','coupled_0.5h','ablation_0.5h'),('plotted',PLOTTED,ABLATE.replace('protein','transcript'))]});return v


def run(folder):
    parent=folder.parent/'p21_ncs';protected=json.loads((parent/'held_results.json').read_text());prior=json.loads((parent/'earlier.json').read_text())['groups'];widths,_=all_scales(parent,19);records={};groups={}
    for g in (PRIMARY_H,*MN):
        early=parent/(g+'_early.npz')
        if digest(early)!=prior[g]['packet']:raise ValueError(g)
        with np.load(early) as x,np.load(parent/(g+'_frozen.npz')) as bank,np.load(parent/(g+'_outcomes.npz')) as labels:
            y=labels['target'];seen=labels['observed'];z=x['early'];ids=x['ids'];f=x['field'];cells=x['cell'];names=bank['names'].tolist();raw=abs(bank['values']-y[:,None]);scaled=raw/widths[g][:,None]
            check=protected['groups'][g];_,s=score_groups(scaled[seen],f[seen],cells[seen]);np.testing.assert_allclose(s.mean(axis=0),[check['methods'][n]['normalized'] for n in names])
            grow=split_growth(z,f);masks={'p21_higher_rise':grow,'p21_lower_rise':~grow}
            if g==PRIMARY_H:
                clock=np.arange(-1440,541,15);marker=harvard_panel(folder.parent,'december2018','traces_CFP',clock);prot=harvard_panel(folder.parent,'december2018','traces_Texas',clock);np.testing.assert_array_equal(marker[0],ids);np.testing.assert_array_equal(prot[0],ids);h=int(np.flatnonzero(clock==0)[0]);at,now=geminin_strata(marker[-1],h);p=prot[-1];responded=p[:,np.flatnonzero(clock==300)[0]]-p.min(axis=1)>np.exp(.302)
                masks.update(geminin_positive_at_exposure=at,geminin_low_at_exposure=~at,geminin_positive_at_issue=now,geminin_low_at_issue=~now)
                for level,v in [('positive',at),('low',~at)]:
                    for r,m in [('early_p21',responded),('no_early_p21',~responded)]:masks['exposure_'+level+'_'+r]=v&m
            side=folder/(g+'_strata.npz');save_npz(side,dict(ids=ids,**masks));groups[g]=dict(mask_file=digest(side),strata={k:evaluate(names,scaled,raw,f,cells,seen&m,int(sum(m))) for k,m in masks.items()})
    for k in ('p21_higher_rise','p21_lower_rise'):
        group_labels=list(MN);val=[]
        for g in group_labels:
            v=groups[g]['strata'][k];val.append([v['methods'][n]['normalized'] for n in names])
        a=np.array(val);records[k]={n:paired_contrast(a,names,on,off) for n,on,off in [('native',NATIVE,ABLATE),('project','coupled_0.5h','ablation_0.5h')]}
    save_json(folder/'review.json',dict(parent=digest(parent/'held_results.json'),groups=groups,minnesota=records))


if __name__=='__main__':run(Path(sys.argv[1]))
