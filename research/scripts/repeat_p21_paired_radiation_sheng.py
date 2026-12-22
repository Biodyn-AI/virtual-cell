"""Numerically reproduce Sheng et al.'s p53-dependent wild-type and mutant p21 equations."""
import io
import sys
import numpy as np
from repeat_p21_paired_radiation_model import p53_future, unit

EXAMPLES={
    '3b':(218.66,209.84,.27,0.,'basal'), '3c':(82.83,232.46,.16,0.,'basal'),
    '3d':(399.73,204.90,.77,9.32,'g1_s'), '3e':(28.08,152.11,.20,12.84,'s_g2'),
    's5f_g1_s':(418.65,196.18,.85,8.33,'g1_s_off'), 's5f_s_g2':(27.88,151.02,.20,12.74,'s_g2_off'),
    's5i':(398.31,204.76,.77,8.92,'gradual')}


def rate_at(time,params):
    production,threshold,loss,switch,form=params
    if form=='gradual' and time>=switch:loss*=50-49*np.exp(-.25*(time-switch))
    elif form=='g1_s' and time>=switch or form=='s_g2' and time<switch:loss*=50
    elif form=='g1_s_off' and time>=switch or form=='s_g2_off' and time<switch:production=0.
    return production,threshold,loss


def course(driver,initial,params,delay,steps_per_hour):
    output=np.empty_like(driver);output[:,0]=initial;y=initial.copy();n=driver.shape[1]
    for t in range(1,n):
        boundaries=np.linspace(t,t+1,steps_per_hour+1)
        # Split precisely at the published S-phase change and at the delayed hourly
        # optical knots. The linear driver is evaluated at each subinterval midpoint.
        for crossing in (params[3], np.floor(t-delay)+1+delay):
            if t<crossing<t+1:boundaries=np.sort(np.append(boundaries,crossing))
        for left,right in zip(boundaries[:-1],boundaries[1:],strict=True):
            production,threshold,loss=rate_at((left+right)/2,params);flux=[]
            for point in (left,right):
                sample=np.clip(point-delay-1,0.,n-1);lower=int(sample);upper=min(n-1,lower+1)
                s=driver[:,lower]+(sample-lower)*(driver[:,upper]-driver[:,lower]);flux.append(production*s**4/(threshold**4+s**4))
            # Exact substep solution for linearly interpolated production and
            # constant loss, including fiftyfold faster S-phase degradation.
            k=(right-left)*loss;take=-np.expm1(-k);weight=1/take-1/k if k>1e-5 else .5+k/12
            target=(flux[0]+weight*(flux[1]-flux[0]))/loss;y+=take*(target-y)
        output[:,t]=y
    return output


def predict(z,up):
    offset=z.min(axis=1);z0=z-offset[:,None];p=up-up.min(axis=1)[:,None];width=np.ptp(up,axis=1);bank={}
    for future in ('harmonic','persist','constant'):
        ext=p53_future(unit(up))*width[:,None] if future=='harmonic' else np.repeat(p[:,-1,None],6,axis=1)
        signal=np.column_stack([p,ext]);
        if future=='constant':signal=np.broadcast_to(p[:,:1],signal.shape)
        errors=[];final=[]
        for name,params in EXAMPLES.items():
            c=course(signal,z0[:,0],params,1.4,24);historical=c[:,:16];center=historical.mean(axis=1);a=historical-center[:,None];b=z-z.mean(axis=1)[:,None]
            coef=np.maximum(0,(a*b).sum(axis=1)/np.maximum((a*a).sum(axis=1),1e-10));intercept=z.mean(axis=1)-coef*center
            base='sheng_'+name+'_'+future;bank[base+'_raw']=offset+c[:,-1];bank[base+'_affine']=intercept+coef*c[:,-1];errors.append(np.mean(abs(z-(intercept[:,None]+coef[:,None]*historical)),axis=1));final.append(bank[base+'_affine'])
        bank['sheng_selected_'+future]=np.stack(final,axis=1)[np.arange(len(z)),np.argmin(errors,axis=0)]
        # The published mutant equation has no S-phase-dependent clearance. An
        # extra projection with the mutant-specific delay is available at both sites.
        c=course(signal,z0[:,0],EXAMPLES['3b'],1.2,24);bank['sheng_model4_1p2h_'+future]=offset+c[:,-1]
    # Verify a changing paired driver across the fastest registered degradation switch.
    verify=np.column_stack([p[:3],p53_future(unit(up[:3]))*width[:3,None]])
    check=course(verify,z0[:3,0],EXAMPLES['3d'],1.4,96)
    coarse=course(verify,z0[:3,0],EXAMPLES['3d'],1.4,24)
    if np.max(abs(check-coarse)/(1+abs(check)))>.008:raise ValueError('Native integration refinement failed')
    return bank


if __name__=='__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as p:ids=p['ids'];bank=predict(p['early'],p['upstream'])
    stream=io.BytesIO();np.savez_compressed(stream,ids=ids,names=np.array(list(bank)),values=np.column_stack(list(bank.values())));sys.stdout.buffer.write(stream.getvalue())
