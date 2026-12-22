"""Calibrate conditional estimates of RNA redistribution on held training genes."""
import numpy as np
from scipy.optimize import minimize

from vhcell.systems_polysomes_context import calibrate, consensus, smooth_location, stack_matrix


METHODS = ['conditional_adjustment','constant_adjustment','no_rotation_adjustment',
           'four_adjustment','regional_adjustment','three_convex','four_convex','three_calibrated']


def anchor(p):
    # Profile median, calibrated regional core, regional mixed, then calibrated full.
    return .5*p[:,:,0]+.25*(p[:,:,1]+p[:,:,2])


def objective(beta,mat,y):
    """Smoothed median loss in training units with shrinkage to the fixed average."""
    err = mat@beta-y
    distance = np.hypot(err,.08)
    return (distance.mean()+.002*np.dot(beta,beta),
            mat.T@(err/distance)/len(err)+.004*beta)


def design(p,x,mode,location,scale,q):
    """Every feature of a held row uses only its own reference measurement."""
    z = p/scale
    if mode=='constant_adjustment':
        return z[:,:,:3]
    floor = np.log2(1+1/q)
    abundance = x[:,:,:2].mean(2)
    amount = np.maximum(0.,abundance+floor)
    detected = -np.expm1(-amount/(.35*floor))
    level = np.tanh((abundance-location[0])/location[1])
    gap = np.tanh(x[:,:,2])
    if mode=='regional_adjustment':
        change = z[:,:,3]-z[:,:,1]
        return np.stack((change,change*level),axis=-1)*detected[:,:,None]

    # Large global shifts should not obscure disagreement among the predictors.
    width = 4 if mode=='four_adjustment' else 3
    experts = z[:,:,:width]
    diff = experts[:,:,1:]-experts[:,:,:1]
    columns = [experts, .55*diff*level[:,:,None], .35*diff*gap[:,:,None],
               .20*np.stack([level,gap,level*gap,level**2,gap**2],axis=2)]
    if mode!='no_rotation_adjustment':
        offsets = np.broadcast_to(np.eye(z.shape[1]), (*level.shape,z.shape[1]))
        columns.extend([.5*offsets, .25*offsets*level[:,:,None], .15*offsets*gap[:,:,None]])
    else:
        columns.append(np.full((*level.shape,1),.5))
    return np.concatenate(columns,axis=2)*detected[:,:,None]


def adjust(p,x,support,y,query,assay,flags,q):
    """Fit on double-excluded predictions, then evaluate once on the final held group."""
    if (y.ndim!=2 or p.shape!=(*y.shape,4) or query.shape!=(len(flags),y.shape[1],4)
            or x.shape!=(*y.shape,6) or assay.shape!=(len(flags),y.shape[1],6)
            or len(support)!=len(p) or q not in (.1,1.)
            or not all(np.isfinite(v).all() for v in (p,x,support,y,query,assay,flags))):
        raise ValueError('Invalid prediction matrix')
    location = smooth_location(x)
    scale = max(.001,1.4826*np.median(np.abs(y)))
    target = ((y-anchor(p))/scale).ravel()
    info = dict(scale=scale,location=location.tolist())
    predictions = {}
    for mode in METHODS[:5]:
        z = design(p,x,mode,location,scale,q)
        mat = z.reshape(-1,z.shape[-1])
        fit = minimize(objective,np.zeros(z.shape[-1]),args=(mat,target),jac=True,
                       method='L-BFGS-B',options=dict(ftol=1.e-11,gtol=1.e-6,maxiter=750,maxls=40))
        if not fit.success:
            raise ArithmeticError(fit.message)
        info[mode] = fit.x.tolist()
        predictions[mode] = anchor(query)+scale*(design(query,assay,mode,location,scale,q)@fit.x)
    for width,mode in ((3,'three_convex'),(4,'four_convex')):
        beta = consensus(p[:,:,:width],y)
        predictions[mode] = query[:,:,:width]@beta
        info[mode] = beta.tolist()
    beta = calibrate(stack_matrix(p[:,:,:3],x,support,location),y)
    predictions['three_calibrated'] = stack_matrix(query[:,:,:3],assay,flags,location)@beta
    info['three_calibrated'] = beta.tolist()
    return predictions,info
