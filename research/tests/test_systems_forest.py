"""Synthetic fixtures only. No acquisition, assay loader or model checkpoint."""
from types import SimpleNamespace
import numpy as np
import pytest

from vhcell import systems_forest as model


def test_synthesis_pulses_rise_and_decay_at_expected_boundaries():
    basis = model._basis(np.array([30.]), np.array([0.,15.,30.,60.,90.,210.,240.]))[0]
    np.testing.assert_allclose(basis[0], 0.)
    np.testing.assert_allclose(basis[1], [(1. - 2**-.5)/.5, 0., 0.])
    np.testing.assert_allclose(basis[2], [1.,0.,0.])
    np.testing.assert_allclose(basis[3], [.5,2/3,0.])
    np.testing.assert_allclose(basis[4], [.25,1.,0.])
    np.testing.assert_allclose(basis[5], [1/64,1/16,1.])
    np.testing.assert_allclose(basis[6], basis[5]/2)


def test_support_features_match_literal_refits_and_have_no_self_observation():
    half = np.array([40.,240.])
    elapsed = np.array([15.,30.,45.,80.,30.])
    weights = np.array([1.,1.,1.,1.,2.])
    measured = np.array([[.2,np.nan,.9,-1.,4.], [1.,2.,3.,1.,0.]])
    features, complete = model._support(half, elapsed, measured, weights, elapsed)
    for i, raw in enumerate(measured):
        design = model._basis(half[i:i+1], elapsed)[0]
        for j in range(len(elapsed)):
            keep = np.isfinite(raw)
            keep[j] = False
            gram = np.eye(3) + design[keep].T @ np.diag(weights[keep]) @ design[keep]
            coef = np.linalg.solve(gram, design[keep].T @ (weights[keep]*np.clip(raw[keep], -3, 3)))
            np.testing.assert_allclose(features[i,j,:3],coef,atol=1.e-12)
            np.testing.assert_allclose(features[i,j,7],design[j]@coef,atol=1.e-12)
            np.testing.assert_allclose(features[i,j,10],design[j]@np.linalg.solve(gram,design[j]),atol=1.e-12)
    changed = measured.copy()
    changed[1,2] = -3.
    other, new = model._support(half,elapsed,changed,weights,elapsed)
    np.testing.assert_allclose(features[1,2],other[1,2],atol=2.e-12)
    assert not np.allclose(new[1],complete[1])


def test_signed_path_weights_separate_kinases_and_signs():
    evidence = SimpleNamespace(signaling={('MAPK1','T'):-1., ('AKT1','T'):1.},
                               transcription={('T','A'):.5, ('MAPK3','A'):-.5, ('T','B'):-1.})
    values = model._paths(evidence, ['A','B','isolated'])
    assert values.shape == (3,4,2,2)  # gene, kinase-to-TF hops, ERK/AKT seed, signed/absolute
    np.testing.assert_allclose(values[0,0], [[-.5,.5],[0.,0.]])
    np.testing.assert_allclose(values[0,1], [[-.25,.25],[.25,.25]])
    np.testing.assert_allclose(values[1,1], [[.5,.5],[-.5,.5]])
    np.testing.assert_allclose(values[2], 0.)


def fixtures(n=140):
    genes = np.array([f'SYN{i:04d}' for i in range(n)])
    sign = np.where(np.arange(n)%4<2,1.,-1.)
    evidence = SimpleNamespace(
        transcription={('T',g):s for g,s in zip(genes,sign)},
        signaling={('MAPK1','T'):1.}, rna_minutes={}, spans={}, demand={}, protein_minutes={})
    minutes = np.array([0.,10.,20.,30.,45.,60.,90.,120.,300.])
    values = (1.-np.exp(-minutes[:,None]/30.))*sign[None,:]
    native = dict(genes=genes,minutes=minutes,rna=values,precursor=2*values,protein=.3*values)
    training = [(genes,minutes[[2,4,6]],values[[2,4,6]].T)]
    return evidence, training, genes, native


def test_forecast_determinism_permutation_future_and_mechanism_ablation():
    evidence, training, genes, native = fixtures()
    query = np.array([75.,0.,20.])
    training[0][2][0,0]=np.nan
    original = training[0][2].copy()
    output = model.predict(evidence,training,genes,query,native)
    assert output.shape==(len(genes),3) and output.dtype==np.float64 and np.isfinite(output).all()
    np.testing.assert_array_equal(output[:,1],0.)
    for key in ('precursor','rna','protein'):
        native[key][native['minutes']>90] = 4.
    permuted = [(g[::-1], t, v[::-1]) for g,t,v in training]
    reversed_native = {k:(v if k=='minutes' else v[::-1] if k=='genes' else v[:,::-1])
                       for k,v in native.items()}
    prediction = model.predict(evidence,permuted,genes[::-1],query,reversed_native)
    np.testing.assert_allclose(prediction[::-1],output,atol=1.e-13)
    np.testing.assert_allclose(training[0][2],original, equal_nan=True)
    disabled = model.predict(None,training,genes,query,None,biological=False)
    assert not np.allclose(disabled,output)
    assert np.mean(np.sign(output[:,0])==np.sign(training[0][2][:,1]))>.95


def test_disabled_and_empty_training_do_not_read_biology_or_invent_activity():
    genes = ['SYN1','SYN2']
    missing = [(genes,[5.,20.],np.full((2,2),np.nan))]
    observed = model.predict(None,missing,genes,[5.,10.],None,biological=False)
    np.testing.assert_array_equal(observed,0.)
    fit = [(['SYN1'],[15.],np.array([[2.]])), (['SYN2'],[30.],np.array([[-1.]]))]
    output = model.predict(None,fit,genes,[15.,30.],None,biological=False)
    assert (output[0]>0).all() and (output[1]<0).all()


def test_strict_shapes_and_identities():
    evidence,training,genes,native=fixtures(3)
    for invalid in [[],training*3,[(genes,[15,15],np.ones((3,2)))],
                    [(genes,[15],np.ones((2,1)))],[(genes,[15],np.full((3,1),np.inf))],
                    [(['X','X'],[10],np.ones((2,1)))]]:
        with pytest.raises(ValueError):
            model.predict(evidence,invalid,genes,[10],native)
    for altered in [dict(genes=['X','Y','Z']),dict(minutes=[0,5]),dict(minutes=[5,4,3]),
                    dict(protein=np.full((3,3),0.))]:
        with pytest.raises(ValueError):
            model.predict(evidence,training,genes,[10],{**native,**altered})
    with pytest.raises(ValueError):
        model.predict(evidence,training,genes,[-1],native)


def test_other_genes_in_prediction_half_cannot_teach_the_correction():
    evidence, training, genes, native = fixtures()
    minutes = [30.,90.]
    expected = model.predict(evidence, training, genes, minutes, native)
    # Gene zero gets trees fit only on odd genes. Change every other even gene.
    training[0][2][2::2] *= -2.
    actual = model.predict(evidence, training, genes, minutes, native)
    np.testing.assert_array_equal(expected[0],actual[0])
    assert not np.array_equal(expected[2],actual[2])


def test_historical_arms_do_not_observe_query_genes_absent_from_source():
    evidence, training, genes, native = fixtures()
    symbols, times, values = training[0]
    extra = (np.append(symbols,'UNREQUESTED'), times, np.vstack((values,[50.,50.,50.])))
    expected = model.predict(evidence, training, genes, [5.,50.], native)
    actual = model.predict(evidence, [extra], genes, [5.,50.], native)
    np.testing.assert_array_equal(expected, actual)
