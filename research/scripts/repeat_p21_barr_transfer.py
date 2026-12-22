"""Simulate the authors' original deterministic p21 model and match only earlier optical states."""
import ast
import re
import numpy as np
from scipy.integrate import solve_ivp


def read_equations(source):
    section='';parts={};initial={};params={};states=[];rhs=[];extra=[];event=''
    for original in source.decode('latin1').splitlines():
        if original.startswith('**********'):
            section=original.split('MODEL ',1)[1];continue
        row=original.split('%',1)[0].strip()
        if not row or section not in ('STATES','PARAMETERS','VARIABLES','REACTIONS','EVENTS'):continue
        if section=='EVENTS':event=row;continue
        key,value=map(str.strip,row.split('=',1));value=value.replace('^','**')
        if section=='PARAMETERS':params[key]=float(value);continue
        if key.endswith('(0)'):initial[key[:-3]]=float(value);continue
        tree=ast.parse(value,mode='eval')
        if any(not isinstance(node,(ast.Expression,ast.BinOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.UnaryOp,ast.USub,ast.UAdd,ast.Name,ast.Load,ast.Constant)) for node in ast.walk(tree)):raise ValueError(value)
        if section=='STATES':
            match=re.fullmatch(r'd/dt\((\w+)\)',key)
            if match is None:raise ValueError(key)
            states.append(match.group(1));rhs.append(value)
        else:
            if not key.isidentifier():raise ValueError(key)
            extra.append('    '+key+'='+value)
    if len(states)!=15 or event!='SphaseExit = ge(Dna, 1), rDsRc, 1':raise ValueError('Different source dimensions or event')
    body=['def original(t,values,rDsRc,kDeP21aRc):','    '+','.join(states)+'=values',*extra,'    return ['+','.join(rhs)+']']
    exec('\n'.join(body),{'__builtins__':{},**params},parts)
    return states,np.array([initial.get(s,0.) for s in states]),parts['original']


def simulate(rhs,y,minutes,end_index,exited=False,clearance=1.):
    """Stop at the printed DNA threshold, then restart with irreversible complex disassembly."""
    clocks=np.asarray(minutes,dtype=float);last=clocks[-1]
    if last==0:return np.repeat(y[:,None],len(clocks),axis=1),exited
    def integrate(start,stop,values,after):
        fit=solve_ivp(rhs,(start,stop),values,args=(float(after),clearance),events=None if after else wrap_event,method='LSODA',rtol=2e-8,atol=2e-10,dense_output=True)
        if not fit.success:raise ValueError(fit.message)
        return fit
    def wrap_event(t,v,*unused):return v[end_index]-1
    wrap_event.terminal=True;wrap_event.direction=1
    first=integrate(0,last,y,exited or y[end_index]>=1)
    if first.t_events and len(first.t_events[0]):
        cut=first.t_events[0][0];before=clocks<=cut;output=np.empty((len(y),len(clocks)))
        if before.any():output[:,before]=first.sol(clocks[before])
        if not before.all():output[:,~before]=integrate(cut,last,first.y_events[0][0],True).sol(clocks[~before])
        return output,True
    return first.sol(clocks),exited or y[end_index]>=1


def library(source):
    names,y,rhs=read_equations(source);di=names.index('Dna');damage=names.index('Dam');p=names.index('tP21');u=names.index('P53');rows=[]
    for age in range(0,25,4):
        initial,exited=simulate(rhs,y,[60*age],di)
        for dose,increment in enumerate((0,.1,1.)):
            start=initial[:,0].copy();start[damage]+=increment
            earlier,flag=simulate(rhs,start,60*np.arange(1,17),di,exited)
            intact,_=simulate(rhs,earlier[:,-1],60*np.arange(1,7),di,flag)
            ablated,_=simulate(rhs,earlier[:,-1],[360],di,flag,0.)
            full=np.column_stack([earlier,intact]);rows.append((full[p],full[u],ablated[p,-1],dose,age,full[di]))
    return dict(p21=np.stack([r[0] for r in rows]),p53=np.stack([r[1] for r in rows]),ablated=np.array([r[2] for r in rows]),dose=np.array([r[3] for r in rows]),age=np.array([r[4] for r in rows]),dna=np.stack([r[5] for r in rows]))


def optical(z,templates):
    scale=np.ptp(np.percentile(z,[10,90],axis=1),axis=0);w=scale[scale>0];floor=max(1e-10,.1*np.median(w)) if len(w) else 1.
    observed=z-z.mean(axis=1)[:,None];sim=templates[:,:16]-templates[:,:16].mean(axis=1)[:,None];s=np.maximum(0,(observed@sim.T)/np.maximum((sim*sim).sum(axis=1),1e-12))
    error=np.stack([np.mean(abs(observed-s[:,j,None]*t),axis=1) for j,t in enumerate(sim)],axis=1)/np.maximum(scale,floor)[:,None]
    return error,s


def match_templates(z,u,direct,p21,p53,disabled,dose):
    ze,s=optical(z,p21);ue,_=optical(u,p53);paired=.5*(ze+ue);bank={}
    def soft(errors):
        weights=np.exp(-8*(errors-errors.min(axis=1)[:,None]));return weights/weights.sum(axis=1)[:,None]
    for state,terminal in [('intact',p21[:,-1]),('disabled',disabled)]:
        predictions=z[:,-1,None]+s*(terminal-p21[:,15])
        for condition,errors in [('both',paired),('p21',ze)]:
            bank['barr_'+condition+'_soft_'+state]=(predictions*soft(errors)).sum(axis=1);bank['barr_'+condition+'_winner_'+state]=predictions[np.arange(len(z)),errors.argmin(axis=1)]
        if state=='intact':
            for j in (0,1,2):
                use=dose==j;bank['barr_both_dose_'+str(j)]=(predictions[:,use]*soft(paired[:,use])).sum(axis=1)
        bank['barr_blend_'+state]=.5*(direct+bank['barr_both_soft_'+state])
    return bank
