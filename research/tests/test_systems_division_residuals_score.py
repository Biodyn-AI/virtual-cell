from scripts import systems_division_residuals_score as scorer


def test_all_earlier_combinations_remain_eligible():
    old = [f'prior{i}' for i in range(395)]
    names = old+['environment_joint',*scorer.m.NAMES[:-1]]
    labels = old+[a+'+'+b for j,a in enumerate(old) for b in old[j+1:]]
    expanded,groups = scorer.extend(names,labels,{'original':range(26),'refits':[1,2]})
    assert [expanded[i] for i in groups['history995']]==labels+['environment_joint']
    assert [expanded[i] for i in groups['refits']]==['residuals_together','residuals_pooled',
                                                     'residuals_together+residuals_pooled']
    assert len(set(expanded))==len(expanded)==82621
    assert 'residuals_joint' not in expanded
