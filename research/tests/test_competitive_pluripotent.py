from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_unique_expression_indices_drop_ambiguous_symbols():
    from competitive_pluripotent_inputs import unique_indices
    assert unique_indices(['R','M','R','B'],['B','R','M'])==([0,2],[3,1])


def test_reliability_mix_uses_half_disagreement():
    from competitive_pluripotent import reliability_mix
    h=np.array([[1.,-.5]]);c=np.array([[-1.,.5]])
    out=reliability_mix(h,c,np.array([[1.,0.]]),np.array([[1.,-1.]]))
    assert out[0,0]==1.
    assert abs(out[0,1])<1.e-6


def test_row_correlations_and_tied_identification():
    from competitive_pluripotent import row_correlations, identification
    truth=np.array([[1.,2.,1.],[2.,0.,2.]])
    assert np.allclose(row_correlations(truth,truth),[1.,1.])
    assert np.allclose(row_correlations(truth,np.ones_like(truth)),0)
    assert identification(truth,np.tile(truth[0],(2,1)))['median_rank']==1.5


def test_partition_is_disjoint_and_independent_of_file_order():
    from competitive_pluripotent_partition import partition
    ids=[f'gene{i}' for i in range(300)]
    groups=partition(ids)
    assert groups==partition(ids[::-1])
    assert len(groups['development'])==180 and len(groups['validation'])==len(groups['test'])==60
    assert set(groups['test']).isdisjoint(groups['validation']+groups['development'])


def test_observation_converts_bulk_mean_and_scales_ntc_variance():
    from competitive_pluripotent_observation import observation
    baseline=np.log1p(np.array([1.,2.,0.]))
    fold=np.array([[np.log(1.5),0.,0.]])
    out=observation(fold,baseline,np.array([1.,.5,0.]),1.)
    assert np.isclose(out['population_log'][0,0],fold[0,0])
    assert np.isclose(out['ntc_z'][0,0],fold[0,0]/.25)
    assert np.all(out['population_log'][0,1:]==0)


def test_receiving_content_digest_tracks_axes_and_values_across_storage_formats():
    from competitive_pluripotent import outcome_digest
    held = dict(genes=np.array(['A','B']), targets=np.array(['X','Y']),
                split=np.array('test'), axes_sha256=np.array('published'),
                effect=np.array([[1.,np.nan],[0.,2.]], dtype='<f4'))
    alternate = np.asfortranarray(held['effect'].astype('>f4'))
    assert outcome_digest(held) == outcome_digest({**held,'effect':alternate})
    assert outcome_digest(held) != outcome_digest({**held,'genes':held['genes'][::-1]})
    alternate[1,0] = 1.
    assert outcome_digest(held) != outcome_digest({**held,'effect':alternate})
