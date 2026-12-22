"""Opt-in effective DUSP6 transcriptional activity driven by the native Hill signal."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import lsim


@dataclass(frozen=True)
class Dusp6Memory:
    gain_per_source_second: float
    tau_seconds: float
    resting_H: float

    def __post_init__(self):
        values=(self.gain_per_source_second,self.tau_seconds,self.resting_H)
        if not all(math.isfinite(x) for x in values) or self.gain_per_source_second<0 or self.tau_seconds<=0 or not 0<self.resting_H<1:
            raise ValueError('Expected nonnegative inducible gain, positive relaxation time, and 0 < resting H < 1')

    def inputs(self,h,basal,gain):
        """Steady inducible activity and the immediate basal contribution per promoter."""
        h=np.asarray(h)
        if not np.isfinite(h).all() or np.any((h<0)|(h>1)):
            raise ValueError('Native Hill input outside [0,1]')
        # Positive relative excess reaches one half when H reaches twice its resting value.
        return 1-self.resting_H/np.maximum(h,self.resting_H), basal+gain*np.minimum(h,self.resting_H)

    def rhs(self,state,h,active_promoter,basal,native_gain,loss):
        """Seconds, dimensionless activity and cytoplasmic RNA nM, with a live promoter input."""
        activity,rna=state
        target,immediate=self.inputs(h,basal,native_gain)
        return ((target-activity)/self.tau_seconds,
                active_promoter*(immediate+self.gain_per_source_second*activity)-loss*rna)

    def replay(self,seconds,h,active_promoter,initial_rna,basal,native_gain,loss,*,instantaneous=False):
        """Continuous linear ODE solution with linearly interpolated inputs on a uniform grid.

        For this constant-promoter native protocol the independent nuclear drive can be supplied
        from a full 1196-state simulation. Each row returns [activity, RNA nM]. The algebraic
        instantaneous ablation applies the same gain to U directly.
        """
        t=np.asarray(seconds,dtype=float)
        if t.ndim!=1 or len(t)<2 or t[0]!=0 or not np.allclose(np.diff(t),t[1],rtol=1e-12,atol=0) or t[1]<=0:
            raise ValueError('Uniform increasing source seconds starting at zero required')
        u,base=self.inputs(h,basal,native_gain)
        if u.shape!=t.shape or min(active_promoter,initial_rna,loss)<=0:
            raise ValueError('Invalid driver or promoter/RNA/loss domain')
        rate=1/self.tau_seconds
        extra=active_promoter*self.gain_per_source_second
        matrix=np.array([[-rate,0.],[0. if instantaneous else extra,-loss]])
        coefficients=np.array([[rate,0.],[extra if instantaneous else 0.,active_promoter]])
        _,_,states=lsim((matrix,coefficients,np.eye(2),np.zeros((2,2))),
                         U=np.column_stack((u,base)),T=t,X0=[0.,initial_rna],interp=True)
        if instantaneous:
            states[:,0]=u
        if not np.isfinite(states).all() or np.any(states[:,1]<=0):
            raise ValueError('Nonfinite trajectory or nonpositive RNA')
        return states
