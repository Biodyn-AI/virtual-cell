"""990. Joint calibration feasibility and best possible gain per bootstrap draw."""
import json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import isotonic_regression
from scripts import systems_division_isotonic as prior
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-joint-limit'
PLAN = 'e0329848834a3a7a54d583d2824931372a1200777d55b878771fc9cfbb169f1d'
BASE = 'c63d19ed81ab49f9122d24066165178a7cd93e1c9feb0b79f623b01ceb8913b2'


def direct(score,y,idx,mix):
    w = (mix/np.bincount(idx))[idx]
    keep = w>0
    _,rank = np.unique(score[keep],return_inverse=True)
    total = np.bincount(rank,weights=w[keep])
    level = np.bincount(rank,weights=(w*y)[keep])/total
    fit = isotonic_regression(level,weights=total).x
    return w[keep]@((fit[rank]-y[keep])**2)


def compress(score,y,idx):
    # For any upstream fitted value a, the best allowed level on a negative-only
    # run is a itself. A prefix with no events has zero optimal loss.
    steps = np.unique(score[y>0])
    band = np.searchsorted(steps,score,side='right')-1
    keep = band>=0
    count = np.bincount(idx)
    cells = idx[keep]*len(steps)+band[keep]
    def aggregate(z):
        return np.bincount(cells,weights=z[keep],minlength=len(count)*len(steps)).reshape(
            len(count),len(steps))/count[:,None]
    return aggregate(np.ones_like(y)),aggregate(y)


@njit
def best_loss(mass,pos):
    """Pool neighboring blocks with decreasing empirical event rates."""
    weight = np.empty(mass.shape[1])
    hits = np.empty(mass.shape[1])
    loss = np.zeros(len(mass))
    for sample in range(len(mass)):
        end = 0
        for col in range(mass.shape[1]):
            if mass[sample,col]==0:
                continue
            weight[end],hits[end] = mass[sample,col],pos[sample,col]
            while end and hits[end-1]*weight[end]>hits[end]*weight[end-1]:
                weight[end-1] += weight[end]
                hits[end-1] += hits[end]
                end -= 1
            end += 1
        for col in range(end):
            loss[sample] += hits[col]*(1.-hits[col]/weight[col])
    return loss


def benchmark(table):
    n = len(table)
    w,mass = sampling.draws(n)
    scenarios = np.vstack((np.full(n,1/n),(1.-np.eye(n))/(n-1),w))
    best = np.hstack([(scenarios[k:k+128]@table).min(1) for k in range(0,len(scenarios),128)])
    return scenarios,mass,best


def describe(panel,score,calibrated,samples):
    y,idx = panel[:2]
    w,mass,rival = samples
    counts = np.bincount(idx)
    offset = 1+len(counts)
    actual = w@(np.bincount(idx,weights=(y-calibrated)**2)/counts)
    total,pos = compress(score,y,idx)
    ceiling = np.hstack([best_loss(block@total,block@pos)
                         for block in (w[j:j+256] for j in range(0,len(w),256))])
    assert np.all(ceiling<=actual+1.e-11)
    check = np.r_[0,np.linspace(1,len(w)-1,12,dtype=int)]
    gap = max(abs(float(direct(score,y,idx,w[i])-ceiling[i])) for i in check)
    assert gap<1.e-11
    def gains(loss):
        gain = rival-loss
        return dict(point=gain[0],omissions=gain[1:offset].tolist(),
                    bounds=sampling.limits(gain[offset:],mass))
    return dict(curve=gains(actual),envelope=gains(ceiling),direct_error=gap,
                intervals=pos.shape[1],draws=int(mass.sum())),np.column_stack((rival,actual,ceiling))


def run():
    assert __debug__
    b.checked(Path('docs/systems_division_joint_limit_plan.md'),PLAN)
    receipt = json.loads(b.checked(prior.HOME/'limits.json',BASE).read_text())
    assert receipt['prior']==prior.PRIOR
    prior_result = json.loads(prior.previous('verification.json').read_text())
    b.checked(prior.previous('assessment/scores.json'),prior_result['scores'])
    results = {}
    for mask in ('all','resolved'):
        c,g = [prior.panel(k,mask) for k in ('Clemson20','Granada')]
        draws = [benchmark(panel[3]) for panel in (c,g)]
        # Mandatory resamples have enough mass individually to control the exact
        # lower percentile. The Granada draws instead enter the quantile below.
        wc,mc,bc = draws[0]
        wc,bc = wc[np.r_[np.ones(7,bool),mc>=147]],bc[np.r_[np.ones(7,bool),mc>=147]]
        np.testing.assert_array_equal(wc,prior.mandatory())
        wg,bg = draws[1][0][:276],draws[1][2][:276]
        weights = np.zeros((len(wc)+len(wg),281))
        weights[:len(wc),:6],weights[len(wc):,6:] = wc,wg
        rival = np.r_[bc,bg]
        np.testing.assert_allclose([bc[0],bg[0]],receipt['panels'][mask]['common']['best'],
                                   atol=1.e-13,rtol=0.)
        records = {}
        output = dict(scenarios=weights,benchmark=rival)
        y,idx = np.r_[c[0],g[0]],np.r_[c[1],g[1]+6]
        for name in prior.SOURCES:
            scores = np.r_[c[2][name],g[2][name]]
            values,ranks = np.unique(scores,return_inverse=True)
            answer,dual,curve = prior.solve(y,ranks,idx,weights,rival)
            prior.verify(y,idx,ranks,weights,rival,dual,curve,answer)
            output.update({name+'_knots':values,name+'_curve':curve,name+'_dual':dual})
            issue = curve[ranks]
            split = len(c[0])
            for i,(tag,panel,fit) in enumerate([('clemson',c,issue[:split]),('granada',g,issue[split:])]):
                diagnostic,table = describe(panel,panel[2][name],fit,draws[i])
                answer[tag] = diagnostic
                output[name+'_'+tag] = table
            print(mask,name,answer['decision'],answer['lower'],answer['upper'],flush=True)
            records[name] = answer
        path = HOME/(mask+'.npz')
        with path.open('xb') as f:
            np.savez(f,**output)
        records['witness'] = b.digest(path)
        results[mask] = records
    print('Limits',save(HOME/'limits.json',dict(study=990,plan=PLAN,prior=BASE,panels=results)),flush=True)


if __name__=='__main__':
    run()
