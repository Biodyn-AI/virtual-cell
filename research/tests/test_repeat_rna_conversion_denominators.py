import numpy as np
from repeat_rna_conversion_denominators import reported_ratios


def test_read_and_base_denominators_and_percent_scale():
    # Three of ten reads converted, one twice; there were 32 convertible bases.
    counts = np.array([[10, 32, 4, 3, 1], [1, 0, 0, 0, 0]])
    fields = reported_ratios(counts)
    assert fields['one_converted_read'][0] == .3
    assert fields['two_converted_read'][0] == .1
    assert fields['converted_base'][0] == .125
    assert fields['percent/converted_base'][0] == 12.5
    assert np.isnan(fields['converted_base'][1])
