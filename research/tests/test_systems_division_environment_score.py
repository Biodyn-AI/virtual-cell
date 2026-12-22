from scripts import systems_division_environment_score as score


def test_field_extends_history_without_own_mixtures():
    earlier = [f'method{i}' for i in range(384)]
    prior_pairs = [a+'+'+b for j,a in enumerate(earlier) for b in earlier[j+1:]]
    before = earlier+prior_pairs
    names = earlier+['population_joint',*score.m.NAMES[:-1]]
    labels,groups = score.extend(names,before,{'full':range(len(before)),'local':[1,len(earlier)]})
    assert len(labels)==78210 and len(set(labels))==len(labels)
    assert [labels[i] for i in groups['history994']]==before+['population_joint']
    assert [labels[i] for i in groups['local']]==['method1','method0+method1']
    assert [labels[i] for i in groups['refits']]==['environment_reference','environment_difference',
                                                   'environment_reference+environment_difference']
    assert not any('environment_joint' in k for k in labels)
