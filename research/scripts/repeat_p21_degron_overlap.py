"""Estimate held-safe cross-fitted overlap between the earlier wild-type and mutant optical histories."""
import hashlib
import io
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler


def features(p21,p53):
    out=[]
    for y in (p21,p53):
        delta=np.diff(y,axis=1);out.extend([y[:,0],y[:,-1],y.mean(axis=1),np.ptp(np.percentile(y,[10,90],axis=1),axis=0),y[:,-1]-y[:,-4],np.maximum(delta,0).sum(axis=1),np.minimum(delta,0).sum(axis=1)])
    return np.column_stack(out)


def stable_folds(ids):
    return np.array([int.from_bytes(hashlib.sha256(str(i).encode()).digest()[:8],'big')%5 for i in ids])


def weights(X,g,folds):
    probability=np.empty(len(g))
    for k in range(5):
        val=folds==k;fit=~val;scale=RobustScaler().fit(X[fit]);model=LogisticRegression(C=1.,max_iter=2000,tol=1e-8).fit(scale.transform(X[fit]),g[fit]);probability[val]=model.predict_proba(scale.transform(X[val]))[:,1]
        if model.n_iter_.max()>=2000:raise ValueError('Logistic fit did not converge')
    return np.where(g==1,1-probability,probability),probability


def differences(X,g,w):
    means=[];variances=[]
    for k in (0,1):
        keep=g==k;m=np.average(X[keep],weights=w[keep],axis=0);means.append(m);variances.append(np.average((X[keep]-m)**2,weights=w[keep],axis=0))
    return (means[1]-means[0])/np.maximum(1e-12,np.sqrt((variances[0]+variances[1])/2))


if __name__=='__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:ids=b['ids'];X=features(b['early'],b['upstream']);group=b['group']
    folds=stable_folds(ids);w,p=weights(X,group,folds);out=io.BytesIO();np.savez_compressed(out,ids=ids,group=group,folds=folds,weight=w,probability=p,before=differences(X,group,np.ones(len(w))),after=differences(X,group,w));sys.stdout.buffer.write(out.getvalue())
