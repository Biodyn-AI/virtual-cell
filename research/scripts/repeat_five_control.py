"""Correct estimated protein frequencies for the visible profile of the target cells."""
import numpy as np

from scripts.repeat_five_component import project, GRID
from scripts.repeat_five_smooth import PILOT

METHODS = ('control_peer','control_own','control_half','control_rotated','control_pool',
           'control_personal','control_linear','control_joint')


def coefficients(x,y,verify=False):
    """Fit the peer regressions without the receiving person's paired rows."""
    n,m,d=x.shape
    z=x-x.mean(1,keepdims=True)
    observed=(y[:,:,:,None]<=GRID[:-1]).reshape(n,m,-1)
    response=observed-observed.mean(1,keepdims=True)
    gram=z.transpose(0,2,1)@z/m
    moment=z.transpose(0,2,1)@response/m
    eye=np.eye(d)
    gp=(gram.sum(0)-gram)/(n-1)+.1*eye
    rp=(moment.sum(0)-moment)/(n-1)
    peer=np.linalg.solve(gp,rp)
    gp_local=gram+2*eye
    own=np.linalg.solve(gp_local,moment)
    joint=np.linalg.solve(gp_local,moment+2*peer)
    gap=max(abs(gp@peer-rp).max(),abs(gp_local@own-moment).max(),
            abs(gp_local@joint-moment-2*peer).max())
    if verify:
        for i in (0,n-1):
            keep=np.arange(n)!=i
            a=z[keep].reshape(-1,d)
            b=response[keep].reshape(len(a),-1)
            other=np.linalg.lstsq(np.vstack([a,np.sqrt(.1*len(a))*eye]),
                                  np.vstack([b,np.zeros_like(peer[i])]),rcond=None)[0]
            direct=np.linalg.lstsq(np.vstack([z[i],np.sqrt(2*m)*eye]),
                                   np.vstack([response[i],np.sqrt(2*m)*other]),rcond=None)[0]
            gap=max(gap,abs(other-peer[i]).max(),abs(direct-joint[i]).max())
    if not gap<1.e-9:
        raise ArithmeticError('Unverified conditional adjustment')
    return peer,own,joint,float(gap)


def predict(x,y,w,idx,old,verify=False):
    """Predict held-block distributions. Only the retained 96 responses enter."""
    n=len(x)
    if (n<2 or x.shape!=(n,128,20) or y.shape!=(n,128,6) or w.shape!=(n,128)
            or old.shape!=(n,len(PILOT),6,64) or idx.shape!=(n,32) or idx.dtype.kind not in 'ui'
            or idx.min()<0 or idx.max()>=128 or np.diff(np.sort(idx,axis=1),axis=1).min()==0
            or not np.isfinite(w).all() or w.min()<=0):
        raise ValueError('Require 32 unique held rows and 96 paired observations per person')
    mask=np.ones((n,128),dtype=bool)
    mask[np.arange(n)[:,None],idx]=False
    retained=x[mask].reshape(n,96,20)
    measured=y[mask].reshape(n,96,6)
    weight=w[mask].reshape(n,96)
    weight=weight/weight.sum(1,keepdims=True)
    delta=x[~mask].reshape(n,32,20).mean(1)-np.einsum('ij,ijk->ik',weight,retained)
    peer,own,joint,gap=coefficients(retained,measured,verify)
    _,_,linear,linear_gap=coefficients(retained[:,:,:5],measured,verify)
    def adjust(model,d):
        return np.einsum('ij,ijk->ik',d,model).reshape(n,6,64)
    anchor=old[:,PILOT.index('smooth_joint')]
    shift=adjust(joint,delta)
    raw=np.stack([anchor+adjust(peer,delta),anchor+adjust(own,delta),anchor+.5*shift,
                  anchor+adjust(joint,np.roll(delta,1,axis=0)),old[:,PILOT.index('pool_joint')]+shift,
                  old[:,PILOT.index('shift_joint')]+shift,anchor+adjust(linear,delta[:,:5]),
                  anchor+shift],axis=1)
    p,err=project(raw.reshape(-1,64))
    return p.reshape(raw.shape),max(err,gap,linear_gap)


def decision(reports):
    def passes(r,k):
        return r[k]['interval97_5'][0]>0 and min(r[k]['leave_one_gain'])>0
    def veto(keys):
        return any(r[k]['interval97_5'][1]<0 for r in reports.values() for k in keys)
    controls=('smooth_joint','control_peer','control_rotated')
    favorable=[s for s,r in reports.items() if passes(r,'full') and passes(r,'full_65536')]
    credit=[s for s,r in reports.items() if all(passes(r,k) for k in controls)]
    return dict(advance=len(favorable)>=2 and not veto(['full']),favorable=favorable,
                attributed=len(credit)>=2 and not veto(controls),attribution_sites=credit)
