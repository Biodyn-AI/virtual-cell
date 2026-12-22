"""Replace only the molecular member of the frozen p21 ensemble with a published native or empirical cycle."""
import numpy as np
from repeat_p21_adaptive_rank import MEMBERS,adaptive,percentiles
from repeat_p27_predict import corrected


def calibrated_profiles(x,raw,q,t,h,folds,profiles,empirical_oof,query):
    y=percentiles(raw,t);n=len(y);controls={};all_oof={};coefficients={}
    def stack(tag,prior_oof,prior_query):
        names=[*MEMBERS,tag]
        a=np.column_stack([empirical_oof[k] for k in MEMBERS]+[prior_oof])
        b=np.column_stack([query[k] for k in MEMBERS]+[prior_query])
        return adaptive(a,b,y,t,h,names)
    rebuilt,_=stack('intact_both',empirical_oof['intact_both'],query['intact_both'])
    for tag,profile in profiles.items():
        by_fold={}
        for fold in range(4):
            train=folds!=fold;val=~train
            past=corrected(x[train],percentiles(raw[train],t[train]),x[val],t[train],t[val],profile[:n][train],profile[:n][val])
            for k,v in past.items():
                if k not in by_fold:by_fold[k]=np.full(n,np.nan)
                by_fold[k][val]=v
        current=corrected(x,y,q,t,h,profile[:n],profile[n:])
        for k,v in current.items():
            name='lang_'+tag+'_'+k;controls[name]=v;controls[name+'_blend']=.5*(v+query['extra_average'])
            if not np.isfinite(by_fold[k]).all():raise ValueError('Missing held calibration prediction')
            all_oof[name]=by_fold[k]
        resolved,coefficients[tag]=stack('lang_'+tag+'_both',by_fold['both'],current['both'])
        controls.update({'stack_lang_'+tag+'_'+k:v for k,v in resolved.items()})
    return controls,coefficients,all_oof,rebuilt['nominee']
