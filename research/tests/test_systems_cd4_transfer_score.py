from scripts import systems_cd4_transfer_score as score


def test_separated_and_public_sets_exclude_the_nominee():
    names = score.model.prior.model.NAMES+score.inputs.PUBLIC+score.model.prior.dpt.METHODS
    labels,spec,groups = score.fields(names)
    assert len(labels)==len(spec)==len(set(labels))==38+3*38*37//2
    assert len(groups['full'][1])==len(labels)-1
    assert len(groups['separate'][1])==37+3*37*36//2
    assert len(groups['public'][1])==6+3*6*5//2
    assert len(groups['previous'][1])==29+3*29*28//2
    assert len(groups['controls'][1])==8+3*8*7//2
    assert all(37 not in spec[j][:2] for j in groups['separate'][1])


def test_rule_blocks_adverse_third_site_and_uncertain_member():
    def row(value):
        return dict(gain=1.,omissions=[.01,.1],limits={'16384':{'family':[value,2.]},
                                                    '65536':{'family':[value,2.]}})
    sites = {site:{k:row(1. if i<2 else -1.) for k in ('full','separate','previous')}
             for i,site in enumerate(score.model.SITES)}
    assert score.decision(sites)['qualifies']
    sites['Berlin']['full']['omissions'][0] = -.01
    assert not score.decision(sites)['qualifies']
    sites['Berlin']['full'] = row(.25)
    sites['CAVA']['full']['limits']['16384']['family'] = [-1.,-.01]
    assert not score.decision(sites)['qualifies']
