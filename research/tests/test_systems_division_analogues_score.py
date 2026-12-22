from scripts import systems_division_analogues_score as scorer


def test_all_earlier_combinations_remain_eligible():
    old = [f'prior{i}' for i in range(406)]
    names = old+['residuals_joint',*scorer.m.NAMES[:-1]]
    labels = old+[a+'+'+b for j,a in enumerate(old) for b in old[j+1:]]
    expanded,groups = scorer.extend(names,labels,{'original':range(26),'refits':[1,2]})
    assert [expanded[i] for i in groups['history996']]==labels+['residuals_joint']
    assert [expanded[i] for i in groups['refits']]==['analogues_observations','analogues_warnings',
                                                     'analogues_observations+analogues_warnings']
    assert len(set(expanded))==len(expanded)==86736
    assert 'analogues_joint' not in expanded


def test_matching_gate_includes_matched_pairs_and_both_laboratories():
    checks = set(scorer.CONTRIBUTION)|set(scorer.m.NAMES[:-1])
    panels = {site:{k:{'absolute':{'975':[.01,.02]}} for k in checks} for site in ('A','B')}
    assert scorer.decisions(list(panels.values()))[1]
    panels['B']['refits']['absolute']['975'][0] = 0.
    assert not scorer.decisions(list(panels.values()))[1]
