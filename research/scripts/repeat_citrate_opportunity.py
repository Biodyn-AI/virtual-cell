"""Diagnose tissue effects using complete donor exclusions."""
import numpy as np


def retained(inputs,observed):
    np.testing.assert_array_equal(inputs['ids'],observed['ids'])
    take=np.isfinite(observed['truth']).all(axis=1)
    x,d,y=inputs['x'][take],inputs['donors'][take],observed['truth'][take]
    ids,kind=inputs['ids'][take],inputs['kind'][take]
    np.testing.assert_array_equal(x[:,9],y[:,0])
    assert len(set(ids))==len(x) and set(kind)=={'tumor','normal'}
    return x,d,y,ids,kind=='tumor'


def designs(features,d,k):
    if (features.ndim!=2 or len(features)!=len(d) or d.shape!=k.shape or d.ndim!=1
            or k.dtype!=np.bool_ or np.any(features<0.) or np.any(features>1.+1.e-12)):
        raise ValueError('Require matching measured fractions, donor and tissue-type columns')
    u=np.sqrt(features[:,-2:])
    ref=np.empty_like(u)
    centered=np.empty_like(u)
    rng=np.random.default_rng(384)
    scrambled=np.empty((8,len(k)),bool)
    for person in np.unique(d):
        who=d==person
        normal=who&~k
        centered[who]=u[who]-u[who].mean(0)
        ref[who]=u[who]-u[normal if normal.any() else who].mean(0)
        for version in scrambled:
            version[who]=rng.permutation(k[who])
    # The same fit always takes square roots and standardizes by the training donors.
    z=((1.+centered)/2.)**2
    reference=((1.+ref)/2.)**2
    role=np.column_stack([features,k])
    out=dict(baseline=features,role=role,deviation=np.column_stack([features,z]),
             mean_role=np.column_stack([role,z]),reference_role=np.column_stack([role,reference]))
    for j,col in enumerate(scrambled):
        out['permuted_'+str(j)]=np.column_stack([features,col])
    return out


def held_out(solver,features,basis,d,conditional,mass):
    out=np.full_like(conditional,np.nan)
    maximum=0.
    for person in np.unique(d):
        held=d==person
        hidden=np.full_like(conditional,np.nan)
        hidden[~held]=conditional[~held]
        forecast,details=solver(features,hidden,basis,mass,d,held,h=.06)
        hidden[held]=123.
        repeat,check=solver(features,hidden,basis,mass,d,held,h=.06)
        np.testing.assert_array_equal(forecast,repeat)
        assert details==check
        maximum=max(maximum,details['stationarity'])
        out[held]=mass[held,None]*forecast
    np.testing.assert_allclose(out.sum(1),mass,rtol=0.,atol=2.e-12)
    assert np.min(out)>=0. and maximum<1.e-9
    return out,maximum
