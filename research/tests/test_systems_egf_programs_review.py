"""Study 859 synthetic tests use no model code or signed outcome packets."""
import numpy as np
import pytest

from scripts import systems_egf_programs_review as review


def test_roster_and_exact_field_boundaries():
    labels = [str(i) for i in range(154)]+list(review.OLD_CONTROLS)+review.NEW
    names,groups = review.roster(labels)
    assert len(set(names))==53487
    assert names[:189]==labels and names[189]=='25%:0+1'
    assert names[-1]=='75%:856.boost+856.similarity'
    assert {k:len(v) for k,v in groups.items()}==dict(
        field=52922,own_pairs=564,historical=46376,new=6546,controls=1080,
        earlier_controls=715,single=188,program_only=210,unrestricted=53486)
    assert set(groups['field'])==set(groups['new'])|set(groups['historical'])
    assert set(groups['unrestricted'])==set(groups['own_pairs'])|set(groups['field'])
    assert not any(review.NOMINEE in names[i] for i in groups['field'])
    with pytest.raises(ValueError):
        review.roster(labels[::-1])


@pytest.mark.parametrize('studies,width,draws',[(1,3,200),(2,9,180),(2,12,1000)])
def test_against_unscreened_literal_resampling(studies,width,draws):
    rng = np.random.default_rng(width)
    n = rng.integers(1,100,size=(studies,width))
    if width>3:
        n[0,2] = 0
    v = rng.uniform(.002,.3,size=(studies,width,120))*n[:,:,None]
    v[:,:,8] = v[:,:,6]
    groups = {'a':np.arange(120),'b':np.arange(12,65),'tie':np.array([6,8])}
    fixed,winners,retained,minima = review.engine(v,n,groups,8,draws)
    # Build each bootstrap by indexing the original chromosomes with replacement.
    samples = [np.arange(width)]+[np.delete(np.arange(width),i) for i in range(width)]
    samples += list(np.random.default_rng(637).integers(width,size=(draws,width)))
    brute = np.stack([(v[:,c].sum(1)/n[:,c].sum(1)[:,None]).mean(0) for c in samples])
    assert winners['tie']==6 and retained['tie']==2
    for j,cost in fixed.items():
        np.testing.assert_allclose(cost,brute[:,j],atol=2e-14)
    for k,ids in groups.items():
        assert winners[k]==ids[brute[0,ids].argmin()]
        assert 0<retained[k]<=len(ids)
        np.testing.assert_allclose(minima[k],brute[:,ids].min(1),atol=2e-14)


def test_pooled_winner_must_be_shared_and_reselect_omissions():
    counts = np.array([[10,10,10],[1,1,1]])
    means = np.array([[[0.,20.,5.],[0.,20.,1.],[0.,20.,1.]],
                      [[20.,0.,5.],[20.,0.,1.],[20.,0.,1.]]])
    _,winners,_,best = review.engine(means*counts[:,:,None],counts,{'field':np.arange(3)},3,50)
    assert winners['field']==2
    np.testing.assert_allclose(best['field'][:4],[7/3,1.,3.,3.])
    costs = np.array([[[1.,9.],[4.,1.],[5.,1.]]])
    _,_,_,best = review.engine(costs,np.ones((1,3),int),{'field':np.arange(2)},2,16)
    np.testing.assert_allclose(best['field'][1:4],[1.,3.,2.5])
    with pytest.raises(ValueError):
        review.engine(costs,np.zeros((1,3),int),{'field':np.arange(2)},2,16)


def test_both_tails_zero_cost_and_omissions():
    a = np.repeat(.25,23)
    b = np.linspace(.1,1.3,23)
    row = review.contrast('a','b','b',a,b,20,1)
    assert row['gain']==pytest.approx(-.15) and row['gain_pct']==pytest.approx(-150.)
    assert row['omissions']==pytest.approx(b[1:3]-a[1:3])
    assert row['lower_97_5']==pytest.approx(np.percentile(b[3:]-.25,1.25))
    assert row['upper_pct_98_75']==pytest.approx(np.percentile(100*(b[3:]-.25)/b[3:],99.375))
    b[0] = b[-1] = 0
    row = review.contrast('a','b','b',a,b,20,1)
    assert row['gain_pct'] is None and row['upper_pct_95'] is None and row['undefined']==1
    with pytest.raises(ValueError):
        review.match(row,{**row,'gain':.1})


def test_qualification_checks_all_sizes_constituents_and_omissions():
    row = dict(gain=.1,lower_97_5=.01,upper_97_5=.2,omissions=[.01,.07])
    panels = {p:{'run':[row,row.copy()]} for p in review.REQUIRED}
    assert review.decide(panels)=={'run':True}
    for panel,key,value in [(0,'lower_97_5',0.),(1,'gain',-.1),(0,'omissions',[.1,0.]),
                            (2,'upper_97_5',-.1),(3,'upper_97_5',-.02)]:
        slot = panels[review.REQUIRED[panel]]['run']
        slot[1] = {**row,key:value}
        assert review.decide(panels)=={'run':False}
        slot[1] = row.copy()


def test_draw_prefix_and_conditional_repeat():
    np.testing.assert_array_equal(review.weights(10,100),review.weights(10,200)[:111])
    assert review.sizes({'program_only':0,'field':0,'controls':1})==[16384]
    assert review.sizes({'program_only':.01,'field':-.1})==[16384,65536]
    assert review.sizes({'program_only':-.01,'field':.1})==[16384,65536]


def test_replay_checks_all_designated_rows_and_missing_contrasts():
    labels = ['legacy',*review.NEW]
    groups = dict(field=np.array([0,*range(2,len(labels))]),program_only=np.arange(2,len(labels)))
    n = np.asarray([[1,4,8]])
    v = np.ones((*n.shape,len(labels)))*n[:,:,None]
    v[:,:,1] *= 2.
    v[:,:,0] *= .5
    draws = 16384
    expected = []
    cost = [np.full(1+draws+3,x) for x in [.5,2.,*([1.]*12)]]
    for j in (1,6):
        for i,label in enumerate(labels):
            if i==j or j==6 and i==0:
                continue
            expected.append(review.contrast(labels[j],label,label,cost[j],cost[i],draws,1))
    for group,i,size in [('field',0,1),('program_only',2,12)]:
        row = review.contrast(labels[1],group,labels[i],cost[1],cost[i],draws,len(groups[group]))
        row['retained'] = size
        expected.append(row)
    result = review.replay(v,n,labels,groups,len(labels),{'16384':expected})
    assert len(result)==27
    with pytest.raises(ValueError):
        review.replay(v,n,labels,groups,len(labels),{'16384':expected[:-1]})
    with pytest.raises(ValueError):
        review.replay(v,n,labels,groups,len(labels),{'16384':expected,'65536':expected})


def test_changed_pooled_table_fails_even_with_new_pin(tmp_path):
    root = tmp_path.resolve()
    chrom = ['1','2','X']
    names = ['a','b']
    series = ['site_a','site_b']
    counts = np.asarray([[10,2,7],[1,8,2]])
    v = np.ones((2,3,len(names)))
    for i,site in enumerate(series):
        np.savez(root/(site+'_coding.npz'),chromosome=chrom,series=[site],
                 counts=counts[i:i+1],values=v[i:i+1])
    path = root/'pair.npz'
    np.savez(path,chromosome=chrom,series=series,counts=counts,values=v)
    panel = dict(series=series,chromosomes=chrom,observations=[19,11],totals=review.digest(path))
    original,_ = review.check_table(root,'pair',panel,names,panel)
    np.testing.assert_array_equal(original,v)
    v[0,0,1] += .02
    np.savez(path,chromosome=chrom,series=series,counts=counts,values=v)
    with pytest.raises(ValueError,match='digest'):
        review.check_table(root,'pair',panel,names,panel)
    panel['totals'] = review.digest(path)
    with pytest.raises(ValueError,match='pooled'):
        review.check_table(root,'pair',panel,names,panel)


def test_second_csv_projection(tmp_path):
    root = tmp_path.resolve()
    (root/'metrics.csv').write_text('example\n')
    summary = root/'summary.csv'
    text = 'endpoint,gain,omission_min,omission_positive,retained\ntest,0.2,-0.2,1,\n'
    summary.write_text(text)
    rows = [dict(gain=.2,omissions=[-.2,.1])]
    report = dict(metrics=review.digest(root/'metrics.csv'),summary=review.digest(summary),
                  panels=dict(test=dict(runs={'10':rows})))
    review.check_summary(root,report)
    summary.write_text(text.replace('-0.2','-0.1'))
    report['summary'] = review.digest(summary)
    with pytest.raises(ValueError,match='summary row'):
        review.check_summary(root,report)
