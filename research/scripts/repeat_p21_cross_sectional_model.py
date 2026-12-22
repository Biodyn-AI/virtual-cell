"""Issue native p21 degradation priors and identical-input statistical references for Family 87."""
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor,GradientBoostingRegressor,RandomForestRegressor
from sklearn.linear_model import LinearRegression,Ridge,HuberRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from repeat_p21_barr_transfer import read_equations,simulate


def templates(text):
    record={}
    for mode in ('intact','clearance_disabled','p53_disabled'):
        names,origin,original=read_equations(text);driver=original
        if mode=='p53_disabled':
            before=b'kSyMrnaP53 = 0.08';after=b'kSyMrnaP53 = 0.00'
            if text.count(before)!=1:raise ValueError('Different source parameter')
            _,_,driver=read_equations(text.replace(before,after))
        DNA=names.index('Dna');damage=names.index('Dam');curves=[]
        for age in range(0,25,4):
            start,event=simulate(original,origin,[age*60],DNA)
            for increment in (0,.1,1.):
                state=start[:,0].copy();state[damage]+=increment
                full,_=simulate(driver,state,60*np.arange(1,23),DNA,event,0. if mode=='clearance_disabled' else 1.)
                get=lambda k:full[names.index(k)]
                curves.append(np.stack([get('P53'),sum(get(k) for k in ('aPcna','iPcna','aRc','iRc')),get('aRc'),get('Dna'),get('Dam'),get('tCy')-get('CyP21'),get('tP21')],axis=1))
        record[mode]=np.vstack(curves)
    return record


def rank_prior(x,coordinates,projected):
    # Physical template order is p53, total PCNA, its active replication complexes,
    # replicated DNA, incurred damage and free cyclin–CDK2.
    observed=x[:,[0,1,2,4,5,3]];columns=np.asarray([2.,1.,2.,1.,1.,1.]);out=[]
    for row in observed:
        d=((coordinates-row)**2)@columns;idx=np.argsort(d,kind='stable')[:32];weights=np.exp(-8*(d[idx]-d[idx[0]]));out.append(np.average(projected[idx],weights=weights))
    return np.array(out)


def model(x,y,q,curves):
    bank={};all_x=np.vstack([x,q]);related={'direct':np.arange(x.shape[1]),'phenotype':np.array([2,4,6]),'p53_pcna':np.array([0,1,2]),'no_p53':np.arange(1,7)}
    for label,idx in related.items():
        methods={'linear':LinearRegression(),'ridge4':Ridge(4.),'ridge1':Ridge(1.),'ridge12':Ridge(12.),'huber':HuberRegressor(max_iter=1000),
                 'spline':make_pipeline(SplineTransformer(n_knots=3,degree=2),Ridge(1.)),
                 'extra':ExtraTreesRegressor(n_estimators=128,min_samples_leaf=4,random_state=87,n_jobs=1),
                 'forest':RandomForestRegressor(n_estimators=128,min_samples_leaf=4,random_state=87,n_jobs=1),
                 'boost':GradientBoostingRegressor(loss='huber',n_estimators=64,learning_rate=.04,max_depth=2,min_samples_leaf=4,random_state=87),
                 'neighbor3':KNeighborsRegressor(3,weights='distance'),'neighbor7':KNeighborsRegressor(7,weights='distance')}
        for name,est in methods.items():bank[label+'_'+name]=est.fit(x[:,idx],y).predict(q[:,idx])
    for j,key in enumerate(('p53','pcna','pcna_foci','prb','dna','gh2ax','area')):
        bank['marker_'+key]=q[:,j];bank['inverse_'+key]=1.-q[:,j]
    bank['constant']=np.full(len(q),np.median(y))
    bank['p53_minus_foci']=.5+.5*(q[:,0]-q[:,2]);bank['p53_minus_pcna']=.5+.5*(q[:,0]-q[:,1])
    for mode,raw in curves.items():
        ranks=(rankdata(raw,axis=0)-.5)/len(raw);prior=rank_prior(all_x,ranks[:,:6],ranks[:,6]);cal=prior[:len(x)];query=prior[len(x):]
        residual=Ridge(4.).fit(x,y-cal).predict(q);adjusted=query+residual
        bank['native_'+mode]=query;bank['residual_'+mode]=adjusted;bank['blend_'+mode]=.5*(adjusted+bank['direct_extra'])
        bank['slope_'+mode]=LinearRegression().fit(cal[:,None],y).predict(query[:,None])
    return bank
