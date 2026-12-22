from repeat_hspc_sister_review import review_binned_proportion


def test_separate_likelihood_reader_handles_native_clock_boundaries():
    s=[.8,.5,.4,.1]
    assert review_binned_proportion(s,6,True) == .5-.4
    assert review_binned_proportion(s,4.1,False) == .5
    assert review_binned_proportion(s,1.9,False) == 1
