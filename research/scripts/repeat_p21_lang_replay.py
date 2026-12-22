"""Execute the original Lang 124-species amount-based mass-action SBML using SciPy LSODA."""
import csv
import io
import xml.etree.ElementTree as ET
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix


def mass_action(stoich,coeff,left,right):
    n,m=stoich.shape
    # Precompute nonzero Jacobian coordinates. A repeated factor produces both terms of d(A²)/dA.
    net=stoich.tocoo()
    coordinates=[];other=[];scale=[]
    for dx,rest in ((left,right),(right,left)):
        active=dx[net.col]!=n;reactions=net.col[active]
        coordinates.extend(net.row[active]*n+dx[reactions])
        other.extend(rest[reactions]);scale.extend(net.data[active]*coeff[reactions])
    coordinates=np.asarray(coordinates);other=np.asarray(other);scale=np.asarray(scale)
    def rhs(t,y):
        values=np.r_[y,1.]
        return stoich@(coeff*values[left]*values[right])
    def jac(t,y):
        values=np.r_[y,1.]
        return np.bincount(coordinates,weights=scale*values[other],minlength=n*n).reshape(n,n)
    return rhs,jac


def read_network(raw):
    tree=ET.fromstring(raw);species=tree.findall('.//{*}species')
    names=[s.get('id') for s in species];index={v:i for i,v in enumerate(names)}
    if len(index)!=124 or any(s.get('hasOnlySubstanceUnits')!='true' or s.get('boundaryCondition')!='false' for s in species):
        raise ValueError('Different amount-based model')
    if any(tree.findall('.//{*}'+kind) for kind in ('event','rateRule','initialAssignment','functionDefinition')):
        raise ValueError('Unsupported dynamics would be lost')
    initial=np.asarray([float(s.get('initialAmount','0.')) for s in species])
    numeric={n.get('id'):float(n.get('value')) for n in tree.findall('.//{*}parameter') if n.get('value') is not None}
    numeric.update({n.get('id'):float(n.get('size')) for n in tree.findall('.//{*}compartment')})
    reactions=tree.findall('.//{*}reaction');net=np.zeros((len(names),len(reactions)));coeff=[];factors=[]
    for i,r in enumerate(reactions):
        for kind,sign in [('Reactants',-1.),('Products',1.)]:
            for ref in r.findall('{*}listOf'+kind+'/{*}speciesReference'):
                net[index[ref.get('species')],i]+=sign*float(ref.get('stoichiometry'))
        law=r.find('{*}kineticLaw/{*}math/{*}apply');nodes=list(law)
        if nodes[0].tag.rsplit('}',1)[-1]!='times' or any(n.tag.rsplit('}',1)[-1]!='ci' for n in nodes[1:]):
            raise ValueError('Unsupported non-mass-action rate')
        symbols=[v.text.strip() for v in nodes[1:]]
        molecular=[index[k] for k in symbols if k in index]
        if len(molecular)>2:raise ValueError('Higher molecularity')
        factors.append(molecular+[len(names)]*(2-len(molecular)))
        coeff.append(np.prod([numeric[k] for k in symbols if k not in index]))
    assignments={}
    for r in tree.findall('.//{*}assignmentRule'):
        nodes=list(r.find('{*}math/{*}apply'))
        if nodes[0].tag.rsplit('}',1)[-1]!='plus' or any(n.tag.rsplit('}',1)[-1]!='ci' for n in nodes[1:]):
            raise ValueError('Unsupported native observation')
        assignments[r.get('variable')]=[index[v.text.strip()] for v in nodes[1:]]
    if len(reactions)!=669 or len(assignments)!=8:raise ValueError('Different native dimensions')
    left,right=np.asarray(factors).T
    return names,initial,assignments,mass_action(csr_matrix(net),np.array(coeff),left,right)


def run_network(xml,observables,parameters,measurements):
    names,initial,rules,(rhs,jac)=read_network(xml)
    grid=60.*np.arange(96*60+1)
    sol=solve_ivp(rhs,(0.,grid[-1]),initial,method='LSODA',t_eval=grid,jac=jac,rtol=1e-8,atol=.001)
    if not sol.success or sol.y.shape!=(124,len(grid)) or not np.isfinite(sol.y).all():raise ValueError(sol.message)
    states=dict(zip(names,sol.y));params={n['parameterId']:float(n['nominalValue']) for n in parameters}
    curves={};check={}
    for obs in observables:
        name=obs['observableId'];intercept,remainder=obs['observableFormula'].split(' + ',1);gain,terms=remainder.split(' * ',1)
        pred=params[intercept]+params[gain]*sum(states[k.strip()] for k in terms.strip('() ').split('+'))
        rows=[r for r in measurements if r['observableId']==name]
        y=np.array([float(r['measurement']) for r in rows]);aligned=np.interp([float(r['time']) for r in rows],grid,pred)
        rmse=np.mean((aligned-y)**2)**.5
        curves[name]=pred
        check[name]=dict(n=len(y),rmse=float(rmse),pearson_r=float(np.corrcoef(y,aligned)[0,1]),relative_rmse_vs_mean=float(rmse/y.std()))
    cycle={}
    for k in ('tCCNB','aCCNB'):
        curve=sol.y[rules[k]].sum(axis=0);curves[k]=curve
        peaks=find_peaks(curve,distance=600,prominence=.1*np.ptp(curve))[0]
        if len(peaks)<4:raise ValueError('The published model failed to cycle')
        cycle[k]=dict(peaks_h=(peaks/60).tolist(),period_h=float(np.median(np.diff(peaks))/60))
    curves['time_s']=grid
    return curves,dict(cycles=cycle,source_fit=check,solver=dict(nfev=int(sol.nfev),njev=int(sol.njev),nlu=int(sol.nlu)))


def table_bytes(raw):
    return list(csv.DictReader(io.StringIO(raw.decode()),delimiter='\t'))
