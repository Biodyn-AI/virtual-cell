from itertools import combinations
import numpy as np
import pytest

from scripts.repeat_convex_audit import reconstruct, optimum, compare, targetwise, summary_rows


def test_recover_exact_residual_inner_products_in_arbitrary_panel_order():
    residual = np.random.default_rng(42).standard_normal((2,4,50))
    expected = residual@residual.transpose(0,2,1)/50
    roster = list('abcd')
    names = [*roster,'population']
    entries = [np.mean(r*r,axis=1) for r in residual.transpose(1,0,2)]
    entries.append(np.zeros(2))
    for a,b in combinations(range(4),2):
        names.append(roster[a]+'+'+roster[b])
        entries.append(np.mean(((residual[:,a]+residual[:,b])/2)**2,axis=1))
    gram = reconstruct(np.stack(entries,axis=1),names,list('dca'))
    np.testing.assert_allclose(gram,expected[:,[3,2,0]][:,:,[3,2,0]],atol=1.e-14)
    with pytest.raises(ValueError):
        reconstruct(np.stack(entries,axis=1),names,['population','a'])


def test_interior_and_redundant_boundary_optima():
    for x,truth in [(np.eye(4),.25),(np.array([[2,2],[1,1],[1,1],[1,2]]),2.),
                    (np.array([[1],[-4],[3]]),0.),(np.zeros((2,1)),0.)]:
        weights,lower,upper = optimum(x@x.T)
        assert lower<=truth+1.e-11 and upper>=truth-1.e-11 and upper-lower<1.e-9
        assert weights.min()>=0 and np.isclose(weights.sum(),1)
        assert abs(upper-np.sum((weights@x)**2))<1.e-11
    with pytest.raises(ValueError):
        optimum(np.array([[.4,.7],[.7,.4]]))


def test_agreement_with_exhaustive_faces():
    rng = np.random.default_rng(20261215)
    for _ in range(20):
        x = rng.normal(size=(6,10))
        matrix = x@x.T
        best = np.inf
        for n in range(1,len(x)+1):
            for subset in combinations(range(len(x)),n):
                selected = matrix[np.ix_(subset,subset)]
                solution = np.linalg.solve(selected,np.ones(n))
                if solution.min()>=0:
                    best = min(best,1/solution.sum())
        w,lower,upper = optimum(matrix)
        assert lower<=best+1.e-11 and upper>=best-1.e-11
        np.testing.assert_allclose(w@matrix@w,best,atol=1.e-10,rtol=0.)


def test_near_identical_predictions_with_a_shared_error_component():
    # Exact mixtures are redundant while two nearby forecasts differ by a tiny amount.
    x = np.eye(12)
    mixed = .5*(x+np.roll(x,1,axis=0))
    forecasts = np.vstack([x,mixed,mixed+1.e-9*(x-mixed)])
    w,lo,hi = optimum(forecasts@forecasts.T+.4)
    assert lo<=1/12+.4<=hi+1.e-12
    assert hi-lo<=2.e-10 and np.isclose(w.sum(),1)


def test_donor_and_cohort_choices_are_different_and_no_held_labels_enter_weights():
    # The preferred vertex switches between participants. The cohort has one common choice.
    x = np.array([[[1,2],[2,4]],[[4,2],[2,1]]],float)
    fields = {'one':x,'two':x*1.1,'three':x*1.2}
    base = {key:np.array([.9,1.1]) for key in fields}
    first = compare(fields,base,['left','right'])
    assert first['one']['cohort']['upper']==pytest.approx(2.25)
    assert first['one']['wins']==1
    assert first['one']['lower']==pytest.approx([1.,1.])
    fields['one'] = x[:1].repeat(2,axis=0)
    second = compare(fields,base,['left','right'])
    assert first['one']['transfer_weights']==second['one']['transfer_weights']
    assert first['two']['transfer_weights']!=second['two']['transfer_weights']


def test_target_specific_choice_preserves_people_and_does_not_pool_ucsfs():
    # Distinct preferred mixtures by marker, with two identical people per study.
    x = np.array([[[1.,4.,2.25],[4.,1.,2.25]]]*2)
    scores = {'a':x,'b':x*1.1,'HCC':x*1.2,'HCC_all':x*1.3}
    labels = ['left','right','left+right']
    candidate = {s:np.array([[.9,1.2],[1.3,.5]]) for s in scores}
    field = targetwise(scores,labels,candidate,labels[:2])
    np.testing.assert_allclose(field['a']['upper'],[1.,1.])
    assert field['a']['wins']==1
    expected = field['HCC']['transfer_weights']
    scores['HCC_all'] = x[:,::-1]
    assert targetwise(scores,labels,candidate,labels[:2])['HCC']['transfer_weights']==expected


def test_summary_counts_participants_once_and_preserves_oracle_bound_direction():
    test = np.array([[[1.,4.,2.25],[4.,1.,2.25]]]*2)
    names = ['left','right','left+right']
    sites = {'a':test,'b':test,'HCC_all':test}
    field = targetwise(sites,names,{k:np.full((2,2),.9) for k in sites},names[:2])
    details = {'conventional':field,'original':field}
    rows = list(summary_rows(details,'per_target',draws=500))
    assert len(rows)==16
    pooled = next(row for row in rows if row['site']=='primary_pooled' and row['fit']=='hindsight')
    assert pooled['donors']==4 and pooled['wins']==4
    assert pooled['percent']==pytest.approx(10.)
    assert pooled['upper_97_5']>=pooled['lower_97_5']
    assert pooled['upper_97_5']-pooled['lower_97_5']<1.e-7
