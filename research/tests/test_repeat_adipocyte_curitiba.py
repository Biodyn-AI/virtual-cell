import numpy as np
from repeat_adipocyte_curitiba import contrast

def test_two_run_donors_are_weighted_equally():
    # One technical replicate can be absent, but it does not lower a donor's weight.
    signal=np.array([[[1.,np.nan],[5.,5.],[9.,9.],[0.,0.],[1.,1.],[2.,2.]]])
    assert contrast(signal)[0]==4.

def test_one_complete_donor_is_insufficient():
    value=np.full((1,6,2),np.nan);value[:,0]=1;value[:,3:]=0
    assert np.isnan(contrast(value)[0])

def test_native_excel_text_numeric_and_nonpositive_entries():
    from repeat_adipocyte_curitiba import positive_log
    assert positive_log('8.0E+00')==3
    assert np.isnan(positive_log('0'))
    assert np.isnan(positive_log(''))
