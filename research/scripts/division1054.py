"""1054. Historical ceilings on correcting 1049 while preserving the original ordering."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,isotonic_regression

from scripts import division1049_score as scoring
from scripts import systems_division_renewal as b
from scripts.systems_division_renewal_score import draws,limits

SCORES = '874aa5082271f281c7a42895d7635b9f4c16f95f7985b25351aa52688f175dfa'
ISSUE = 'c92da185879ddf172faf3e417c3c30171acc4c13bfef99827540bbeb7aaf1c61'
SITES = ('Clemson20','Granada','Clemson10')


def uniform(reference):
    return max(0.,-reference['gain'],-min(reference['omission']),-reference['absolute']['99375'][0])


def threshold(gap,penalty,mass):
    """Fraction of class-specific loss removed everywhere to clear the lower limit."""
    def passes(f):
        return limits(gap+f*penalty,mass)['99375'][0]>0
    if not passes(1.):
        return None
    if passes(0.):
        return 0.
    lo,hi = 0.,1.
    for _ in range(45):
        mid = (lo+hi)/2
        if passes(mid):
            hi = mid
        else:
            lo = mid
    return hi


def solver(p,y,records,family):
    """Minimize a weighted sum of recording errors under one common calibration."""
    count = np.bincount(records)
    assert family in ('affine','monotone')
    if family=='monotone':
        _,inv = np.unique(p,return_inverse=True)
    def solve(weight):
        w = (weight/count)[records]
        if family=='affine':
            # Projection onto a >= 0, b >= 0, a+b <= 1 for f(p)=a+bp.
            x = np.column_stack((np.ones(len(p)),p))
            a,beta = np.linalg.lstsq(x.T@(w[:,None]*x),x.T@(w*y),rcond=None)[0]
            options = [(np.average(y,weights=w),0.)]
            if min(a,beta,1-a-beta)>=0:
                options.append((a,beta))
            for z,t in ((p,y),(1-p,1-y)):
                k = np.clip((w@(z*t))/max(1.e-20,w@(z*z)),0,1)
                options.append((0. if z is p else 1.-k,k))
            f = min([u+v*p for u,v in options],key=lambda values:w@((values-y)**2))
        else:
            # Ties in an input probability must stay tied after calibration.
            total = np.bincount(inv,weights=w)
            rate = np.bincount(inv,weights=w*y)/total
            f = isotonic_regression(rate,weights=total).x[inv]
        return np.bincount(records,weights=(f-y)**2)/count
    return solve


def bound(solve,criteria):
    """Bracket the largest worst relative gain with feasible and dual solutions."""
    active = [0,1]
    worst,upper = -np.inf,np.inf
    for _ in range(20):
        rows = criteria[active]
        def objective(v):
            # Include both primary points with positive weight for every fit.
            mix = np.maximum(v,1.e-10)
            mix /= mix.sum()
            g = 100*(1-rows@solve(mix@rows))
            return mix@g,g
        trial = minimize(objective,np.ones(len(rows))/len(rows),method='SLSQP',jac=True,
                         bounds=[(0.,1.)]*len(rows),options=dict(ftol=1.e-11,maxiter=45),
                         constraints=dict(type='eq',fun=lambda x:x.sum()-1.))
        # Every nonnegative normalized mix gives an upper bound even without convergence.
        mix = np.maximum(trial.x,1.e-10)
        mix /= mix.sum()
        loss = solve(mix@rows)
        gains = 100*(1-criteria@loss)
        dual = mix@gains[active]
        if dual<upper:
            upper = dual
            certificate = dict(indices=list(active),weights=mix.tolist())
        if gains.min()>worst:
            worst,chosen = gains.min(),loss
        j = int(gains.argmin())
        if upper-worst<1.e-6 or j in active:
            break
        active.append(j)
    assert worst<=upper+1.e-7
    return dict(attained=worst,upper=upper,loss=chosen.tolist(),certificate=certificate)


def clemson_draws(archive):
    # Read the 7.2 MB member only. Record its own digest and verify the resulting
    # minima against all six signed limits and omission results for each field.
    file = scoring.PREV/'assessment/Clemson20_all.npz'
    with np.load(file) as earlier:
        np.testing.assert_equal(earlier['units'],archive['units'])
        old = earlier['loss']
    assert old.shape==(6,150426)
    digest = hashlib.sha256(old.tobytes()).hexdigest()
    draw,mass = draws(6)
    w = np.vstack([np.ones(6)/6,(1-np.eye(6))/5,draw])
    minimum = np.concatenate([(group@old).min(1) for group in np.array_split(w,22)])
    added = w@archive['extras']
    before = np.minimum(minimum,added[:,:112].min(1))
    return dict(weights=w,mass=mass,history1047=before,full=np.minimum(before,added[:,112:].min(1)),
                member_sha256=digest)


def analysis(panel,archive,losses,field,clemson):
    ref = panel['comparisons'][field]
    k = archive['comparisons'].tolist().index(field)
    omitted = archive['omissions'][:,k]
    np.testing.assert_allclose([omitted.min(),omitted.max()],ref['omission'],atol=1.e-14)
    parts = np.array(panel['birth_event_parts'])
    restore = -parts[:,::2].sum(1)
    lo = ref['absolute']['99375'][0]
    entry = dict(winner=ref['winner'],reference=ref['brier'],point=ref['gain'],worst_omit=omitted.min(),
                 lower=lo,uniform_needed=uniform(ref),added_negative=restore.mean(),
                 gained_positive=parts[:,1::2].sum(1).mean(),
                 reverse_negative_point=ref['gain']+restore.mean(),
                 reverse_negative_omit=(omitted+(restore.sum()-restore)/(len(restore)-1)).min(),
                 reverse_negative_lower_bounds=[lo+restore.min(),lo+restore.max()])
    if clemson:
        w,mass = clemson['weights'],clemson['mass']
        gap = clemson[field]-w@archive['candidate']
        np.testing.assert_allclose(gap[:7],np.r_[ref['gain'],omitted],atol=1.e-13,rtol=0.)
        lower = limits(gap[7:],mass)
        for key in lower:
            np.testing.assert_allclose(lower[key],ref['absolute'][key],atol=1.e-13,rtol=0.)
        entry['reverse_negative_lower'] = limits(gap[7:]+w[7:]@restore,mass)['99375'][0]
    for name,cost in zip(('negative','positive'),losses,strict=True):
        leave = (cost.sum()-cost)/(len(cost)-1)
        item = dict(brier=cost.mean(),point=max(0.,-ref['gain']/cost.mean()),
                    omissions=max(0.,(-omitted/leave).max()),
                    lower_necessary=max(0.,-lo/cost.max()))
        if clemson:
            item['lower_exact'] = threshold(gap[7:],w[7:]@cost,mass)
        entry[name] = item
    return entry


def run():
    assert __debug__
    receipt = json.loads(b.checked(Path('results/division1049_issued.json'),ISSUE).read_bytes())
    summary = json.loads(b.checked(Path('results/division1049_scores.json'),SCORES).read_bytes())
    assert summary['issued']==ISSUE and summary['study']==1049
    report = dict(post_hoc=True,scores=SCORES,panels={},calibration={})
    inputs = []
    for site in SITES:
        ref = summary['panels'][site]['all']
        file = site+'_all.npz'
        archive = b.load(b.checked(scoring.OUT/file,summary['files'][file]))
        packet = b.load(b.checked(scoring.m.HOME/(site+'.npz'),receipt['sites'][site]['file']))
        units,index,count = np.unique(packet['field'],return_inverse=True,return_counts=True)
        np.testing.assert_equal(units,archive['units'])
        p = packet['pred'][:,-1]
        y = (scoring.outcomes(site,packet)>0).astype(float)
        losses = np.array([np.bincount(index,weights=(p-y)**2*(y==j))/count for j in (0,1)])
        np.testing.assert_allclose(losses.sum(0),archive['candidate'],rtol=0.,atol=1.e-12)
        if site=='Clemson20':
            cw = clemson_draws(archive)
            report['clemson_member_sha256'] = cw['member_sha256']
        report['panels'][site] = {field:analysis(ref,archive,losses,field,cw if site=='Clemson20' else None)
                                  for field in ('history1047','full')}
        if site=='Clemson10':
            continue
        j = archive['comparisons'].tolist().index('full')
        omit = (1.-np.eye(len(units)))/(len(units)-1)
        best = archive['omissions'][:,j]+omit@archive['candidate']
        inputs.append((p,y,index,ref['comparisons']['full']['brier'],omit/best[:,None]))
    # Normalize each recording contrast by its own best competitor.
    a,c = inputs
    point = np.zeros((2,281))
    point[0,:6] = 1/(6*a[3])
    point[1,6:] = 1/(275*c[3])
    rows = np.zeros((281,281))
    rows[:6,:6],rows[6:,6:] = a[4],c[4]
    # A single composition with enough exact multiplicity to fill both
    # interpolation endpoints must have positive margin to pass the gate.
    heavy = cw['mass']>=1+np.ceil(.003125*(cw['mass'].sum()-1))
    forced = cw['weights'][7:][heavy]/cw['full'][7:][heavy,None]
    required = np.vstack([point,rows,np.pad(forced,((0,0),(0,275)))])
    report['mandatory_compositions'] = int(heavy.sum())
    for family in ('affine','monotone'):
        solve = solver(np.r_[a[0],c[0]],np.r_[a[1],c[1]],np.r_[a[2],6+c[2]],family)
        for stage,criteria in [('points',point),('omissions',required[:283]),('mandatory',required)]:
            check = bound(solve,criteria)
            loss = np.array(check['loss'])
            check['primary_pct'] = (100*(1-point@loss)).tolist()
            check['worst_omit_pct'] = [100*(1-(site@loss).max()) for site in (rows[:6],rows[6:])]
            delta = cw['full'][7:]-cw['weights'][7:]@loss[:6]
            check['clemson_lower'] = limits(delta,cw['mass'])['99375'][0]
            report['calibration'][family+'_'+stage] = check
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    run()
