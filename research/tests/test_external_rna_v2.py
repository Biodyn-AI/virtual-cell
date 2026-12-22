from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from external_rna_v2 import model_predictions, matched_margin, paired_interval


def test_new_interventions_use_only_source_profiles_and_training_residuals():
    rng=np.random.default_rng(17)
    source=rng.normal(size=(35,24))
    # The trained gene-specific slope plus cross-gene correction has portable signal.
    measured=source[:24] * .8 + .3 * source[:24,::-1]
    settings,predictions=model_predictions(source[:14],measured[:14],source[14:],measured[14:24])
    assert predictions["residual_transfer"].shape==(11,24)
    assert np.isfinite(predictions["residual_transfer"]).all()
    assert np.mean(abs(predictions["residual_transfer"]-(.8*source[24:]+.3*source[24:,::-1]))) < np.mean(abs(source[24:]))
    assert settings["residual_transfer"]["mae"]>=0


def test_identity_checks_mismatches_and_gene_masks_per_observation():
    y=np.array([[1,0,-1,np.nan],[-1,0,1,2.]])
    x=np.array([[1,0,-1,0],[-1,0,1,2.]])
    assert matched_margin(y,x).mean()>1.6
    np.testing.assert_allclose(matched_margin(y,np.zeros_like(x)),0)
    assert paired_interval(np.ones(5))==[1.,1.]


def test_identity_jackknife_eliminates_the_candidate_as_well_as_the_measured_row():
    from external_rna_v2 import identity_statistics
    rng=np.random.default_rng(12)
    y,p=rng.normal(size=(2,9,15))
    y[4,3]=np.nan
    _,leave=identity_statistics(y,p)
    direct=[matched_margin(np.delete(y,i,axis=0),np.delete(p,i,axis=0)).mean() for i in range(len(y))]
    np.testing.assert_allclose(leave,direct)


def test_development_tuned_forecast_reproduces_without_validation_or_target_expression():
    rng=np.random.default_rng(220)
    x,y,q,val=(rng.normal(size=shape) for shape in [(18,31),(18,31),(12,31),(6,31)])
    settings,pred=model_predictions(x,y,q,val)
    _,portable=model_predictions(x,y,q[6:],None,settings['residual_transfer']['settings'])
    np.testing.assert_allclose(portable['residual_transfer'],pred['residual_transfer'],rtol=1e-6,atol=1e-7)
