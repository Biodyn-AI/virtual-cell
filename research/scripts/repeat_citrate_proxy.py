"""Paired tracer measurements for the historical citrate reconstruction."""
import numpy as np

from scripts.repeat_citrate_carbon import carbon_map, design, joint, lift
from scripts.repeat_citrate_condensation import normalized
from scripts.repeat_citrate_smoothing import templates
from scripts.repeat_citrate_within import CALIBRATION

MARKERS = ('pyruvate','aspartate','glutamine')


def read_profile(raw,width,scale):
    if len(raw)!=width or width not in (4,5,6) or scale not in (1.,100.):
        raise ValueError('Require a full fraction or percentage profile')
    missing = np.eye(width)[0]
    if not all(isinstance(v,(int,float,np.number)) for v in raw):
        return missing
    q = np.asarray(raw,float)/scale
    if not np.isfinite(q).all() or q.min()<-.01 or abs(q.sum()-1.)>.05:
        return missing
    q = q.clip(min=0.)
    return q/q.sum() if q[1:].sum()>0 else missing


def combine(original,extra,*,weight=.5,equal=False):
    """Missing profiles have zero heavy mass and do not dilute the other signal."""
    if original.shape!=extra.shape or not 0.<=weight<=1.:
        raise ValueError('Incompatible spectra or blending weight')
    base = original[:,1:].sum(1)
    other = extra[:,1:].sum(1)
    q = (1.-weight)*original+weight*extra
    if equal:
        q[:,1:] = (.5*normalized(original[:,1:])+.5*normalized(extra[:,1:]))*(1.-q[:,[0]])
    q[base==0] = extra[base==0]
    q[other==0] = original[other==0]
    return q


def panel(x,k,g,extra,*,enabled=(True,True,True),weight=.5,equal=False,survivor=False):
    a,b,c = [combine(v,u,weight=weight,equal=equal) if use else v
             for v,u,use in zip((x[:,:4],x[:,4:9],g),extra,enabled,strict=True)]
    precursor = np.column_stack((a,b,x[:,9]))
    basis = templates(CALIBRATION,precursor)[:,1:3]
    table = carbon_map(joint(precursor))
    if survivor:
        last = lift(table,c)
    else:
        last = np.pad(normalized(c[:,1:]),((0,0),(0,1)))
        empty = c[:,1:].sum(1)==0
        last[empty] = table[empty].sum(2)
    return design(precursor,k,c),np.concatenate((basis,last[:,None]),axis=1)


def controls(x,k,g,extra):
    """Build the static designs once per assay. The shuffle requires an outer fold."""
    original = panel(x,k,g,extra,enabled=(False,)*3)
    z,basis = panel(x,k,g,extra)
    arms = {'removed':(*original,.06,True)}
    for j,key in enumerate(MARKERS):
        for label,enabled in [('drop_',np.arange(3)!=j),('only_',np.arange(3)==j)]:
            arms[label+key] = (*panel(x,k,g,extra,enabled=enabled),.06,True)
    for name,options in [('prefer',dict(weight=1.)),('shape',dict(equal=True)),
                         ('quarter',dict(weight=.25)),('lift',dict(survivor=True))]:
        arms[name] = (*panel(x,k,g,extra,**options),.06,True)
    arms['no_direct'] = z,basis[:,:2],.06,True
    arms['no_template'] = z,basis[:,:0],.06,True
    arms['no_type'] = np.delete(z,19,axis=1),basis,.06,True
    arms['uniform'] = z,basis,.06,False
    arms['robust'] = z,basis,.03,True
    columns = [original[0]]
    for v in extra:
        mass = v[:,1:].sum(1,keepdims=True)
        shape = np.divide(v[:,1:],mass,out=np.zeros_like(v[:,1:]),where=mass>0.)
        columns.extend((v,shape,mass/(mass+1.-x[:,9,None]),mass>0.))
    expanded = np.column_stack(columns)
    arms['expanded'] = expanded,basis,.06,True
    arms['expanded_only'] = expanded,basis[:,:0],.06,True
    arms['paired'] = z,basis,.06,True
    return arms


def shuffle(extra,k,held):
    rng = np.random.default_rng(424)
    index = np.arange(len(held))
    for role in (False,True):
        for block in (False,True):
            subset = (k==role)&(held==block)
            index[subset] = rng.permutation(index[subset])
    return tuple(v[index] for v in extra)
