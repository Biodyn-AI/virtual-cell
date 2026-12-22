"""Issue the 2018 p21-CDK2 toggle on genuine paired historical p53 fluorescence."""
import io
import sys
import numpy as np
from scipy.integrate import solve_ivp
from repeat_p21_reyes import translated_rates,reference_rates
from repeat_p21_paired_radiation_model import p53_future, unit


def independent_course(signal):
    state=solve_ivp(lambda t,y:reference_rates(.05,y),(0,100),[100.,100.],method='BDF',atol=1e-10,rtol=3e-9).y[:,-1];output=[state]
    for left,right in zip(signal[:-1],signal[1:],strict=True):
        sol=solve_ivp(lambda t,y:reference_rates(left+(right-left)*t,y),(0,1),state,method='BDF',atol=1e-10,rtol=3e-9)
        if not sol.success:raise ValueError(sol.message)
        state=sol.y[:,-1];output.append(state)
    return np.array(output)


def integrate_bank(rates,signal):
    initial=solve_ivp(lambda t,y:rates(.05,y),(0,100),[100.,100.],method='LSODA',atol=1e-10,rtol=3e-9).y[:,-1]
    state=np.repeat(initial[:,None],len(signal),axis=1);output=[state.T.copy()];h=1/64
    for left,right in zip(signal.T[:-1],signal.T[1:],strict=True):
        step=(right-left)*h
        for k in range(64):
            value=left+k*step;mid=value+.5*step
            a=rates(value,state);b=rates(mid,state+.5*h*a);c=rates(mid,state+.5*h*b);d=rates(value+step,state+h*c)
            state=state+h*(a+2*b+2*c+d)/6
        output.append(state.T.copy())
    return np.stack(output,axis=1)


def predict(z,up,source):
    rates=translated_rates(source);u=unit(up);bank={}
    for name in ('harmonic','persist','constant'):
        extra=p53_future(u) if name=='harmonic' else np.repeat(u[:,-1,None],6,axis=1);signal=.05+.95*np.clip(np.column_stack([u,extra]),0.,1.)
        if name=='constant':signal=np.broadcast_to(signal[:,:1],signal.shape)
        states=integrate_bank(rates,signal);reference=independent_course(signal[0]);np.testing.assert_allclose(states[0],reference,rtol=6e-6,atol=2e-6)
        for k,channel in enumerate(('transcript','protein')):
            y=states[:,:,k];past=y[:,:16];center=past.mean(axis=1);a=past-center[:,None];b=z-z.mean(axis=1)[:,None]
            coef=np.maximum(0,(a*b).sum(axis=1)/np.maximum((a*a).sum(axis=1),1e-10));tag='reyes_'+channel+'_'+name
            bank[tag+'_raw']=y[:,-1];bank[tag+'_affine']=z.mean(axis=1)+coef*(y[:,-1]-center)
    return bank


if __name__=='__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as p:ids=p['ids'];bank=predict(p['early'],p['upstream'],PUBLISHED_SOURCE)
    stream=io.BytesIO();np.savez_compressed(stream,ids=ids,names=np.array(list(bank)),values=np.column_stack(list(bank.values())));sys.stdout.buffer.write(stream.getvalue())
