import numpy as np
import pytest
from repeat_turnover_24h_transfer129 import donor_design, source_panels


def test_held_laboratory_is_masked_for_every_direct_feature_and_fallback():
    a=np.full((8,7),.4);a[:,0]=np.linspace(.1,.8,8);a[4,1:]=np.nan
    training=np.array([True,True,True,True,False,False,False,False]);a[2,2]=np.nan
    f,cols=donor_design(a,training,0);a[:,0]=100
    g,check=donor_design(a,training,0)
    np.testing.assert_equal(cols,check);np.testing.assert_equal(f['growing_median'],g['growing_median'])
    assert np.isfinite(cols).all() and f['dalian'][4]==pytest.approx(.4)


def test_both_primary_receivers_must_hold_out_the_same_genes():
    ids=np.array(list('ABCD'))
    panels=source_panels(ids,{'cambridge':(['A','B','C'],['D']),'nagoya':(['D','A','C'],['B'])})
    assert panels['common'].tolist()==['A','C']
    with pytest.raises(ValueError):source_panels(ids,{'cambridge':(['A','B'],['A']),'nagoya':(['B'],[])})


def test_all_native_clock_methods_receive_the_same_scale_and_residual_rule(tmp_path):
    import json
    from repeat_turnover_24h_transfer129 import ENGINES
    from repeat_turnover_24h_transfer129_release import assemble
    from repeat_turnover_external_data import digest
    root=tmp_path;public=root/'originals/public';public.mkdir(parents=True)
    ids=np.array(['A','B','C']);reference=np.array([.3,.5,.75]);baseline=np.array([.1,.2,.3])
    fixed_names=['candidate']+[f'original_{i}' for i in range(114)]
    np.savez(root/'fixed.npz',ids=ids,names=np.array(fixed_names),values=np.full((3,115),.5),reference=reference,baseline=baseline)
    (root/'source.json').write_text(json.dumps(dict(plan='registered',rosters='rows',field=digest(root/'fixed.npz'),cases={r:r for r in ('direct','residual')})))
    for role in ('direct','residual'):
        for engine in ('conventional',*ENGINES):
            width=7 if engine=='conventional' else 2
            file=public/(role+'_'+engine+'.npz');values=np.repeat(np.array([[.4],[.2],[.1]]),width,axis=1)
            np.savez(file,names=np.array(list('abcdefg')[:width]),values=values,ids=ids)
            h=digest(file);file.with_suffix('.json').write_text(json.dumps(dict(packet=role,source='registered',held_values_decoded=0,output=h,independent_repeat=h)))
    assemble(root)
    with np.load(root/'forecasts.npz') as b:
        assert len(b['names'])==175
        np.testing.assert_allclose(b['values'][:,list(b['names']).index('native/residual/tabicl/a')],[.5,.4,.4])
        np.testing.assert_allclose(b['values'][:,list(b['names']).index('matched/native/direct/tabicl/a')],[.75,.5,.3])


def test_native_column_major_quantile_means_survive_round_trip():
    from repeat_turnover_24h_transfer129_fit import capture_quantiles
    from repeat_kumo_regression import summarize_quantiles
    rng=np.random.default_rng(42)
    sample=np.asfortranarray(rng.random((64,999),dtype=np.float32))
    assert np.any(sample.mean(1)!=sample.copy().mean(1))
    blocks=[]
    original=capture_quantiles(sample,summarize_quantiles,blocks)
    np.testing.assert_array_equal(np.concatenate(blocks).mean(1),original['quantile_average'])
