from scripts import systems_division_transfer_score as scorer


def test_all_earlier_combinations_remain_eligible():
    old = [f'prior{i}' for i in range(438)]
    names = old+['maturity_joint',*scorer.m.NAMES[:-1]]
    labels = old+[a+'+'+b for j,a in enumerate(old) for b in old[j+1:]]
    expanded,groups = scorer.extend(names,labels,{'original':range(26),'refits':[1,2]})
    assert [expanded[i] for i in groups['history1007']]==labels+['maturity_joint']
    assert [expanded[i] for i in groups['refits']]==['transfer_persistence','transfer_diagonal',
                                                     'transfer_persistence+transfer_diagonal']
    assert len(set(expanded))==len(expanded)==101025
    assert 'transfer_joint' not in expanded


def test_contribution_gate_includes_matched_pairs_and_both_laboratories():
    checks = set(scorer.CONTRIBUTION)|set(scorer.m.NAMES[:-1])
    panels = {site:{k:{'absolute':{'975':[.01,.02]}} for k in checks} for site in ('A','B')}
    assert scorer.decisions(list(panels.values()))[1]
    panels['B']['refits']['absolute']['975'][0] = 0.
    assert not scorer.decisions(list(panels.values()))[1]
