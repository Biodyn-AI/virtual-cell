"""Match externally trained 24/48 h RNA responses in the complete signaling network."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from forecast_ccne2_medium_release import cdk_rate
from lineage_clock import load, save
from rb_rna_clock import checked, summary, REFERENCE_HASH
from rb_rna_lineage import two_stage_fold
from rb_rna_network import install, receptor_context, REFS, FROZEN
from vhcell.rna_regulation_profiles import build_research_profile, PROFILE_DIGESTS


def fit_stock(evaluate, start, target):
    """Retain the best joint iterate, since cross-regulation couples the per-gene steps."""
    factors=np.asarray(start,float).copy()
    level=evaluate(factors)
    # Perturb toward the interior of the allowed range, including for rates at either bound.
    shift=np.where(factors<8.,1.,-1.)*.05*np.maximum(1.,factors)
    slope=(evaluate(factors+shift)-level)/shift
    slope=np.maximum(.08,slope)
    best=factors.copy()
    history=[]
    for iteration in range(6):
        error=float(np.mean(abs(np.log2(level/target))))
        if not history or error < min(history):
            best=factors.copy()
        history.append(error)
        if iteration==5 or error<1e-7:
            break
        candidate=np.clip(factors+(target-level)/slope,1/16,16.)
        if np.array_equal(candidate,factors):
            break
        next_level=evaluate(candidate)
        delta=candidate-factors
        # Update only well-separated secants with a positive gain. A small cross-gene
        # residual can otherwise dominate the derivative near convergence.
        valid=abs(delta)>.01
        secant=np.zeros_like(delta)
        np.divide(next_level-level,delta,out=secant,where=valid)
        use=valid & (secant>.08)
        slope[use]=.5*(slope[use]+secant[use])
        factors,level=candidate,next_level
    return best,history,slope


def run_line(parent,training,half_lives):
    genes=sorted(training)
    rates=np.array([training[g]['production'] for g in genes])
    xml,bindings=install(parent,dict(zip(genes,rates)),editable=True)
    rhs=receptor_context(xml)
    rr=rhs.roadrunner
    indices=[rhs.species.index('m_'+g) for g in genes]
    rb_rate=cdk_rate(libsbml.readSBMLFromString(xml).getModel().clone())
    precision=1e-7
    conditioned=solve(rhs,rhs.initial_state,[0,1440],precision).y[:,-1]
    reference=solve(rhs,conditioned,[0,1440,2880,7200],precision).y[indices,1:]
    rr['k320_1']=.55*rb_rate
    rr['palbo_first_input']=1.
    def assign(stage,factors):
        for g,v in zip(genes,factors):
            rr[f'palbo_{stage}_rate_{g}']=v
    def to24(factors):
        assign('first',factors)
        return solve(rhs,conditioned,[0,1440],precision).y[:,-1]
    goal_24=np.array([two_stage_fold(*training[g]['production'],24.,half_lives[g]['half_minutes']/60.)
                      for g in genes])
    goal_48=np.array([training[g]['by_day']['2']['two_stage'] for g in genes])
    first,h24,_=fit_stock(lambda f:to24(f)[indices]/reference[:,0],rates[:,0],2.**goal_24)
    start_day2=to24(first)
    rr['palbo_late_input']=1.
    def to48(factors):
        assign('late',factors)
        return solve(rhs,start_day2,[0,1440],precision).y[indices,-1]/reference[:,1]
    second,h48,_=fit_stock(to48,rates[:,1],2.**goal_48)
    assign('late',second)
    forecasts={}
    for label,rtol in [('standard',precision),('tight',1e-8)]:
        rr['k320_1']=rb_rate
        rr['palbo_first_input']=0.;rr['palbo_late_input']=0.
        initial=solve(rhs,rhs.initial_state,[0,1440],rtol).y[:,-1]
        vehicle=solve(rhs,initial,[0,1440,2880,7200],rtol).y[indices,1:]
        rr['k320_1']=.55*rb_rate;rr['palbo_first_input']=1.
        day1=solve(rhs,initial,[0,1440],rtol).y[:,-1]
        rr['palbo_late_input']=1.
        late=solve(rhs,day1,[0,1440,5760],rtol).y[indices,1:]
        ratios=np.log2(np.column_stack((day1[indices],late))/vehicle)
        forecasts[label]={str(h):dict(zip(genes,ratios[:,i].tolist())) for i,h in enumerate((24,48,120))}
    return dict(forecasts=forecasts,production={g:[float(a),float(b)] for g,a,b in zip(genes,first,second)},
                history_log2_mae={'24':h24,'48':h48},genes=len(bindings),parameterized_xml_sha256=sha256(xml.encode()).hexdigest())


def evaluate(parent):
    training=load(checked(REFS,'rb_rna_lineage_frozen.json.gz',FROZEN))['lines']
    half=load(checked(REFS,'palbociclib_gene_synthesis_fit.json.gz',REFERENCE_HASH))['genes']
    profiles={l:run_line(parent,training[l],half) for l in ('MCF7','T47D')}
    third=load(checked(REFS,'rb_rna_lineage_scores.json.gz',FROZEN))['panels']
    day5=load(REFS/'rb_rna_day5_scores.json.gz')['panels']
    scores={}
    for tag,source,key,clock in [(l,p['2'],l if l=='T47D' else 'MCF7','48') for l,p in third.items()]+[
        ('MCF7_day5',{n:day5[n]['all'] for n in day5},'MCF7','120')]:
        scores[tag]={}
        for norm,panel in source.items():
            rows={g:dict(observed=r['observed'],forecast={'constant':0.,'network':profiles[key]['forecasts']['tight'][clock][g],
                         'reduced':r['forecast']['two_stage']}) for g,r in panel['genes'].items()}
            scores[tag][norm]=summary(rows)
    return dict(profiles=profiles,scores=scores,parent_sha256=PROFILE_DIGESTS['flat90-pol2'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    cli.add_argument('--export-sbml',choices=['MCF7','T47D','CAMA1'])
    args=cli.parse_args()
    parent,_=build_research_profile(background(),'flat90-pol2',REFS)
    if args.export_sbml:
        profile='T47D' if args.export_sbml=='T47D' else 'MCF7'
        params=load(REFS/'rb_rna_network_match.json.gz')['profiles'][profile]['production']
        args.output.write_text(install(parent,params,editable=True)[0])
    else:
        save(args.output,evaluate(parent))
