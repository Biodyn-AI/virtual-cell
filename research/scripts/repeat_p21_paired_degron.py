"""Ablate only S-phase-dependent prospective p21 degradation in the published delayed equation."""
import io
import sys
import numpy as np
from repeat_p21_paired_radiation_sheng import EXAMPLES,course
from repeat_p21_paired_radiation_model import p53_future, unit


def continue_from_issue(signal,state,params,scale):
    m,q,d,ts,form=params;y=state.copy()
    # All printed switch clocks are before hour 16. The published G1–S state
    # still has fast loss; S–G2 and arrested cells revert to their basal loss.
    if form=='g1_s':d*=scale
    h=1/24;take=-np.expm1(-h*d);weight=1/take-1/(h*d)
    for t in range(16,22):
        boundaries=np.linspace(t,t+1,25);knot=np.floor(t-1.4)+1+1.4
        if t<knot<t+1:boundaries=np.sort(np.append(boundaries,knot))
        for left,right in zip(boundaries[:-1],boundaries[1:],strict=True):
            flow=[]
            for k in (left,right):
                index=k-1.4-1;lo=int(index);v=signal[:,lo]+(index-lo)*(signal[:,lo+1]-signal[:,lo]);flow.append(m*v**4/(q**4+v**4))
            kd=(right-left)*d;amount=take if abs((right-left)-h)<1e-12 else -np.expm1(-kd);blend=weight if abs((right-left)-h)<1e-12 else (1/amount-1/kd if kd>1e-5 else .5+kd/12)
            y+=amount*((flow[0]+blend*(flow[1]-flow[0]))/d-y)
    return y


def predict(z,up,direct):
    h=up-up.min(axis=1)[:,None];signal=np.column_stack([h,p53_future(unit(up))*np.ptp(up,axis=1)[:,None]]);offset=z.min(axis=1);start=z[:,0]-offset;errors=[];on=[];off=[];width=np.ptp(np.percentile(z,[10,90],axis=1),axis=0);w=width[width>0];floor=max(1e-10,.1*np.median(w)) if len(w) else 1.
    for case in ('3b','3c','3d','3e'):
        params=EXAMPLES[case];hist=course(signal[:,:16],start,params,1.4,24);center=hist.mean(axis=1);a=hist-center[:,None];b=z-z.mean(axis=1)[:,None];s=np.maximum(0,(a*b).sum(axis=1)/np.maximum((a*a).sum(axis=1),1e-10));errors.append(abs(b-s[:,None]*a).mean(axis=1)/np.maximum(width,floor))
        for store,factor in [(on,50),(off,1)]:store.append(z[:,-1]+s*(continue_from_issue(signal,hist[:,-1],params,factor)-hist[:,-1]))
    risk=np.stack(errors,axis=1);weights=np.exp(-8*(risk-risk.min(axis=1)[:,None]));weights/=weights.sum(axis=1)[:,None];best=risk.argmin(axis=1);bank={}
    for values,kind in [(on,'intact'),(off,'disabled')]:
        v=np.stack(values,axis=1);mix=(v*weights).sum(axis=1);bank['degron_mixture_'+kind]=mix;bank['degron_selected_'+kind]=v[np.arange(len(z)),best];bank['degron_g1s_'+kind]=v[:,2];bank['degron_blend_'+kind]=.5*(direct+mix)
    return bank,weights


if __name__=='__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as p:ids=p['ids'];bank,w=predict(p['early'],p['upstream'],p['direct'])
    stream=io.BytesIO();np.savez_compressed(stream,ids=ids,names=np.array(list(bank)),values=np.column_stack(list(bank.values())),state_weights=w);sys.stdout.buffer.write(stream.getvalue())
