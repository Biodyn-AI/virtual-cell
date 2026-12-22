import numpy as np


def test_transfer_does_not_read_a_query_gene_calibration_label_and_uses_physical_units():
    from repeat_hek_sequence_rates import predict_rates
    score=np.linspace(-2,2,100)
    primary=-2-.4*score
    secondary=primary+.5
    train=np.arange(75)
    query=np.arange(75,100)
    a=predict_rates(primary,secondary,score,train,query)
    np.testing.assert_allclose(a['sequence_linear'],primary[query])
    np.testing.assert_allclose(a['half_sequence'],primary[query])
    changed=secondary.copy();changed[query]=100
    b=predict_rates(primary,changed,score,train,query)
    for name in a:np.testing.assert_array_equal(a[name],b[name])
