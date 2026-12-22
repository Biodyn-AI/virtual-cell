"""Interpolate measured diagonal departures before fitting a shared symmetric residual."""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
import torch
from torch import nn
from scripts.repeat_viability_joint import _features,weights
from scripts.repeat_viability_transfer import references
from scripts.repeat_viability_screen_rule import classify


OFF=np.array([1,2,3,5,6,7])
TRANSPOSE=np.array([2,4,0,5,1,3])


def check(ok,why):
    if not ok:raise ValueError(why)


def off(y):
    check(y.shape[-2:]==(3,3),'Grid expected')
    return y.reshape(*y.shape[:-2],9)[...,OFF]


ROW,COL=np.unravel_index(OFF,(3,3))
MODES=('net_blind','net_observed','net_rank','net_fixed','net_surface')


def base(x):
    formulas=references(x)
    return formulas['isotonic']+(2./3.)*(formulas['product']-formulas['bounded'])


def geometry(x):
    """Distances from every grid coordinate to each of the three diagonal anchors."""
    i,j=np.unravel_index(np.arange(9),(3,3))
    k=np.arange(3)
    rank=(i[:,None]-k)**2+(j[:,None]-k)**2
    effect=((x[:,0,i,None]-x[:,0,None,:])**2+(x[:,1,j,None]-x[:,1,None,:])**2)
    return torch.as_tensor(np.broadcast_to(rank,effect.shape).copy(),dtype=torch.float64),torch.from_numpy(effect)


def kernel(theta,coordinates):
    rank,effect=coordinates
    length=1.5*theta[0].exp()
    noise=.25*theta[-1].exp()
    distance=rank/length.square()+1.e-12
    if len(theta)==3:
        distance=distance+effect/(25.*theta[1].exp()).square()
    r=torch.sqrt(distance)
    K=(1.+r)*torch.exp(-r)
    cross=K[:,OFF]
    system=K[:,[0,4,8]]+noise*torch.eye(3,dtype=torch.float64)
    w=torch.linalg.solve(system,cross.transpose(1,2)).transpose(1,2)
    return w,1.-(w*cross).sum(2)


def process(x,theta):
    check(len(theta) in (2,3) and np.isfinite(theta).all(),'Invalid length scales')
    w,var=kernel(torch.as_tensor(theta,dtype=torch.float64),geometry(x))
    return w.numpy(),var.numpy()


def learn_kernel(x,y,pair,site,n):
    coords=geometry(x)
    residual=y-base(x)
    anchors=torch.tensor(residual.diagonal(axis1=1,axis2=2))
    target=torch.tensor(off(residual))
    mass=torch.tensor(weights(pair,site))
    def cost(params):
        theta=torch.tensor(params,dtype=torch.float64,requires_grad=True)
        w,_=kernel(theta,coords)
        errors=(w*anchors[:,None]).sum(2)-target
        loss=mass@torch.sqrt(1.+errors.square()).mean(1)+.025*theta.square().sum()
        loss.backward()
        return loss.item(),theta.grad.numpy().copy()
    from_zero=np.zeros(n)
    fit=minimize(cost,from_zero,jac=True,method='L-BFGS-B',bounds=[(-3.,3.)]*n,
                 options=dict(maxiter=200,ftol=1.e-13,gtol=1.e-8))
    # Confirm the derivative numerically, including if a parameter hits its bound.
    finite=np.array([(cost(fit.x+axis*1.e-5)[0]-cost(fit.x-axis*1.e-5)[0])/2.e-5 for axis in np.eye(n)])
    check(fit.success and np.max(np.abs(fit.jac-finite))<1.e-6,'Kernel fit or derivative failure')
    return dict(theta=fit.x.tolist(),cost=fit.fun,initial=cost(from_zero)[0],gradient=fit.jac.tolist(),
                derivative_error=float(abs(fit.jac-finite).max()),message=str(fit.message),
                rank=1.5*np.exp(fit.x[0]),effects=25.*np.exp(fit.x[1]) if n==3 else None,
                noise=.25*np.exp(fit.x[-1]))


def interpolate(a):
    coordinate=(ROW+COL)/2.
    return dict(mean=np.broadcast_to(a.mean(1,keepdims=True),(len(a),6)),
                endpoint=.5*(a[:,ROW]+a[:,COL]),
                midpoint=.5*(a[:,np.floor(coordinate).astype(int)]+a[:,np.ceil(coordinate).astype(int)]))


def learn_ridge(x,y):
    r=y-base(x)
    diagonal=r.diagonal(axis1=1,axis2=2)
    response=off(r)
    return Ridge(100.).fit(np.tile(diagonal,(2,1)),np.vstack([response,response[:,TRANSPOSE]]))


def alternatives(x,d,starts,theta,rank,ridge):
    bank={'diagonal_'+k:v for k,v in interpolate(d).items()}
    K=process(x,theta)[0]
    for key,prior in starts.items():
        anchors=d-prior.diagonal(axis1=1,axis2=2)
        simple=interpolate(anchors)
        addons={'half':.5*simple['mean'],**simple,'kernel':(K*anchors[:,None]).sum(2)}
        for rule,update in addons.items():
            bank[key+'_'+rule]=off(prior)+update
    default=starts['start']
    gaps=d-default.diagonal(axis1=1,axis2=2)
    for name,params in [('gp_rank',rank),('gp_fixed',np.zeros(3))]:
        bank[name]=off(default)+(process(x,params)[0]*gaps[:,None]).sum(2)
    raw=ridge.predict(gaps)
    bank['ridge_departure']=off(default)+.5*(raw+raw[:,TRANSPOSE])
    return bank


def net_inputs(x,d,site,mode,theta):
    check(mode in MODES and d.shape==(len(x),3) and np.isfinite(d).all(),'Three measured anchors required')
    initial=base(x)
    _,features=_features(np.ascontiguousarray(x),site,'joint')
    original=features.reshape(2,len(x),9,16)[:,:,OFF]
    extra=np.zeros((len(x),6,11))
    if mode!='net_blind':
        departures=d-initial.diagonal(axis1=1,axis2=2)
        extra[:,:,:3]=d[:,None]/100.-.75
        extra[:,:,3:6]=departures[:,None]/100.
        if mode!='net_observed':
            w,var=process(x,theta)
            extra[:,:,6]=(w*departures[:,None]).sum(2)/100.
            extra[:,:,7:10]=w
            extra[:,:,10]=var
    start=off(initial)/100.+extra[:,:,6]
    tensor=torch.as_tensor(extra,dtype=torch.float32).expand(2,*extra.shape)
    return torch.tensor(start,dtype=torch.float32),torch.cat((original,tensor),dim=3)


def network():
    model=nn.Sequential(nn.Linear(27,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def forward(net,initial,z):
    return initial+.25*net(z).squeeze(-1).mean(0)


def predict(model_states,q,d,qsite,mode,theta):
    inputs=net_inputs(q,d,qsite,mode,theta)
    values=[]
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        net=network()
        for state in model_states:
            net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
            values.append(forward(net,*inputs).numpy().astype(float)*100.)
    pred=np.mean(values,axis=0)
    for key in np.unique(qsite):
        rows=qsite==key
        ceiling=100. if classify(q[rows])==0. else None
        pred[rows]=pred[rows].clip(0.,ceiling)
    return pred


def neural(x,y,pair,site,q,d,qsite,mode,theta,steps=180,seeds=range(3430,3438)):
    source=net_inputs(x,y.diagonal(axis1=1,axis2=2),site,mode,theta)
    target=torch.tensor(off(y)/100.,dtype=torch.float32)
    mass=torch.tensor(weights(pair,site),dtype=torch.float32)
    states=[]
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            net=network()
            optimizer=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01)
            for _ in range(steps):
                error=forward(net,*source)-target
                cost=mass@torch.sqrt(error.square()+.01**2).mean(1)
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                optimizer.step()
            states.append({k:v.numpy().copy() for k,v in net.state_dict().items()})
    return states,predict(states,q,d,qsite,mode,theta)
