from scripts import systems_division_boundary_score as scorer


def test_all_earlier_combinations_remain_eligible():
    old = [f'prior{i}' for i in range(449)]
    names = old+['transfer_joint',*scorer.m.NAMES[:-1]]
    labels = old+[a+'+'+b for j,a in enumerate(old) for b in old[j+1:]]
    expanded,groups = scorer.extend(names,labels,{'original':range(26),'refits':[1,2]})
    assert [expanded[i] for i in groups['history1010']]==labels+['transfer_joint']
    assert [expanded[i] for i in groups['refits']]==['boundary_diagonal','boundary_uniform',
                                                     'boundary_diagonal+boundary_uniform']
    assert len(set(expanded))==len(expanded)==106030
    assert 'boundary_joint' not in expanded


def test_contribution_gate_includes_matched_pairs_and_both_laboratories():
    checks = set(scorer.CONTRIBUTION)|set(scorer.m.NAMES[:-1])
    panels = {site:{k:{'absolute':{'975':[.01,.02]}} for k in checks} for site in ('A','B')}
    assert scorer.decisions(list(panels.values()))[1]
    panels['B']['refits']['absolute']['975'][0] = 0.
    assert not scorer.decisions(list(panels.values()))[1]
