import itertools
import numpy as np
import pytest
from scipy.special import expit,logit
from scripts import systems_division_context as m
from scripts import systems_division_context_score as score


def sample():
    hour = np.repeat(np.arange(24,56,2),4)
    field = np.tile([5,2,2,5],len(hour)//4)
    # Visible event rate and population count must agree within each image.
    size = 8+hour//4+field
    p = np.linspace(.02,.31,len(hour))
    x = np.zeros((len(p),30))
    x[:,0],x[:,9],x[:,10] = hour,np.log(size),field*.021
    n = int((hour<48).sum())
    return dict(p=p,hour=hour,field=field,x=x,prior=np.full(len(p),.07),
                calibration=(np.arange(n)%5==0).astype(int)*3)


def explicit(z,field,t,mode):
    rows = (z['field']==field)
    samples = []
    for i,j in itertools.product(range(-2,3),repeat=2):
        u,v = .6*i,.4*j
        if mode=='ctx_single':
            if i!=j:
                continue
            v = u
        lp = -.5*(i*i+(0 if mode=='ctx_single' else j*j))
        for k in range(3):
            end = t-k*6
            if (mode=='ctx_latest' and k) or (mode=='ctx_lag' and k==0):
                continue
            ix = [np.where(rows&(z['hour']==e))[0] for e in range(end-6,end+1,2)]
            if any(not len(g) for g in ix):
                continue
            pop = [np.rint(np.exp(z['x'][g[0],9])) for g in ix]
            obs = sum(d*n for d,n in zip([1,2,2,1],pop))*z['x'][ix[-1][0],10]
            mu = 0.
            for ids,num in zip(ix[:-1],pop):
                p = z['prior' if mode=='ctx_frequency' else 'p'][ids]
                strength = p/(.1+p)
                mu += num*expit(logit(p)+(1-strength)*u+strength*v).mean()
            lp += 2.**(-k)*(obs*np.log(mu)-mu)
        samples.append([np.exp(lp),u,v])
    w,a,b = np.array(samples).T
    return np.array([w@a,w@b])/sum(w)


@pytest.mark.parametrize('mode',['ctx_frequency','ctx_single','ctx_latest','ctx_lag','context_odds'])
def test_window_state(mode):
    z = sample()
    uv = m.posterior(z,mode)
    for i in [0,6,13,35,46,54,62]:
        direct = explicit(z,z['field'][i],z['hour'][i],mode)
        np.testing.assert_allclose(uv[i],direct,rtol=0.,atol=1.e-13)
    assert np.all(uv[z['hour']<30]==0)


def test_current_and_future_warnings_other_fields_and_outcomes_do_not_enter_drift():
    z = sample()
    old = m.posterior(z,'context_odds')
    z['p'][(z['hour']>=50)|(z['field']==2)] = .95
    z['x'][z['hour']>50,10] = 2.
    z['calibration'][:] = 1
    compare = (z['hour']<=50)&(z['field']==5)
    np.testing.assert_array_equal(m.posterior(z,'context_odds')[compare],old[compare])


def test_skip_gap_and_reject_inconsistent_rates():
    z = sample()
    mask = z['hour']!=48
    for key in ('hour','field','x','prior','p'):
        z[key] = z[key][mask]
    uv = m.posterior(z,'ctx_latest')
    assert np.all(uv[z['hour']>=50]==0)
    z['x'][0,10] = 1.
    with pytest.raises(ValueError):
        m.posterior(z,'context_odds')


def test_pilot_only_penalty_and_direct_score():
    z = sample()
    uv = m.posterior(z,'context_odds')
    weight = m.retention(z,uv)
    n = len(z['calibration'])
    uv[n:] += 0.4
    z['p'][n:] = .99
    assert weight==m.retention(z,uv)
    assert 0<weight<1 and m.retention(z,0*uv)==pytest.approx(.5)
    p = z['p'][:n]
    change = (.1*uv[:n,0]+p*uv[:n,1])/(p+.1)
    def cost(a):
        logits = logit(p)+a*change
        return sum(np.logaddexp(0.,logits)-(z['calibration']>=2)*logits)-2*np.log(a*(1-a))
    assert cost(weight-1.e-4)>cost(weight)<cost(weight+1.e-4)
    z['hour'][n-1] = 48
    with pytest.raises(ValueError):
        m.retention(z,uv)


def test_adjustment_zero_and_endpoints():
    p = np.array([.02,.08,.2,.3])
    uv = np.column_stack((np.ones(len(p)),-np.ones(len(p))))
    np.testing.assert_allclose(m.adjust(p,uv,0.),p)
    assert np.all((m.adjust(p,uv,.5)>p)==(p<.1))


def test_roster_and_bootstrap():
    names = [f'f{i}' for i in range(238)]
    names[:8] = sorted(score.old.OTHER)
    names[208],names[215],names[221],names[229],names[237] = 'renewal','pose_pulse','event_survival','cal_time','incidence'
    names[167], names[177] = 'unrestricted_age','truncated_age'
    names += list(m.parent.NAMES)+list(m.NAMES[:-1])
    labels, groups = score.roster(names)
    assert len(labels)==32896 and len(groups['history922'])==30629 and len(groups['local'])==24531
    assert all(m.NAMES[-1] not in name for name in labels)
    rng = np.random.default_rng(932)
    errors = rng.random((3,len(labels)))
    own, chance = rng.random((2,3))
    _, result, dropped = score.compare(names,errors,own,chance)
    expected = []
    for row in itertools.product(range(3),repeat=3):
        choice = list(row)
        expected.append(errors[choice].mean(0).min()-own[choice].mean())
    full = result['comparisons']['full']
    np.testing.assert_allclose(np.quantile(expected,[.025,.975]),full['absolute']['95'])
    for j in range(3):
        keep = np.arange(3)!=j
        np.testing.assert_allclose(dropped[j,len(names)],errors[keep].mean(0).min()-own[keep].mean())


def test_saved_states_bases_and_pilot_optimum():
    from scripts import systems_division_context_verify as audit
    z = sample()
    base = np.random.default_rng(42).uniform(.02,.7,(16,4))
    forecast,offsets,note = m.estimate(z,base)
    check = audit.check(z,base,forecast,offsets,note)
    assert check['predictions']<1.e-12
    note['retention']['ctx_frequency'] += .005
    with pytest.raises(AssertionError):
        audit.check(z,base,forecast,offsets,note)
