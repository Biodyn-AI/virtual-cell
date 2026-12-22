import numpy as np


def test_recovery_agrees_with_labelled_and_unlabelled_molecule_counts():
    from repeat_rna_recovery_transfer import recovered_log_rate
    rate = np.array([0.03, 0.3, 0.8])
    time = 2.
    for factor in (.25, 1., 4.):
        old = np.exp(-rate*time)
        new = factor*(1-old)
        expected = -np.log(old/(new+old))/time
        np.testing.assert_allclose(np.exp(recovered_log_rate(np.log(rate),time,np.log(factor))),expected)
    extreme = np.array([-30., 0., 8.])
    np.testing.assert_allclose(recovered_log_rate(extreme,3.,0.),extreme,atol=1e-12)


def test_multiplier_recovery_and_leave_one_out_do_not_use_the_excluded_label():
    from repeat_rna_recovery_transfer import calibrate_source, recovered_log_rate
    log_rate = np.linspace(-4.,.5,50)
    observed = recovered_log_rate(log_rate,2.,.75)
    fit,loo,setting = calibrate_source(log_rate,observed,log_rate,2.)
    np.testing.assert_allclose(fit,observed)
    np.testing.assert_allclose(loo,observed)
    assert abs(setting-.75)<1e-12
    altered = observed.copy()
    altered[12] += 20
    _, changed, _ = calibrate_source(log_rate,altered,log_rate,2.)
    assert changed[12] == loo[12]
