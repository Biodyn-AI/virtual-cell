import numpy as np

from scripts import systems_cd4_reliability_score as score


def test_retain_rivals_and_controls():
    base = score.prev.prev
    old = base.old
    earlier = (score.prior.model.NAMES + old.OLDER + old.m.previous.METHODS +
               old.PUBLIC + old.m.NAMES + base.prev.m.personal.NAMES + base.prev.m.NAMES +
               base.m.LOCAL + base.m.NAMES + score.prev.m.NAMES)
    before,_,_ = score.shared.roster(earlier)
    labels,spec,groups = score.roster(earlier+score.shared.m.NAMES)
    assert len(labels)==len(spec)==len(set(labels))==30175
    assert [labels[i] for i in groups['previous'][1]]==before
    assert len(groups['full'][1])==30174
    assert len(groups['separate'][1])==29751
    assert all(141 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==141
    for name in score.m.NAMES[:-1]:
        assert groups[name]==(141,[labels.index(name)])


def test_weights_apply_by_person_and_transfer_to_anchor_only():
    p = np.random.default_rng(42).random((7,4))
    anchor,local,joint,solo = p.T
    lab = np.array([.25,.25,.5])
    person = np.eye(3)[[1,2]]
    pred = score.combine(p,np.array([4,7]),lab,person,np.eye(3)[1],np.eye(3)[2])
    expected = np.column_stack([(anchor+2*joint)/3,(anchor+2*solo)/3,
                               (anchor+2*np.r_[joint[:4],solo[4:]])/3,
                               p[:,[0,2,3]]@lab,p[:,1:]@lab,
                               .6*anchor+.2*(joint+solo),.5*anchor+joint/6+solo/3])
    np.testing.assert_allclose(pred,expected,rtol=0.,atol=1.e-14)
