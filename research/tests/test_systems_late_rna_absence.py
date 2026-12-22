"""Separate early-RNA absence from absence of another source assay."""
import numpy as np
import pytest
from scripts.systems_late_rna_absence import subset


def test_disjoint_channels():
    genes = np.arange(6)
    retained = np.array([[10,0,9,0,3,4],[12,4,0,0,3,4]])
    flags = dict(genes=genes,exon=retained[0]>=4,intron=retained[1]>=4,
                 waters=np.array([False,True,True,False,True,False]))
    observed = subset(genes,flags,retained)
    np.testing.assert_equal(observed,[False,False,False,True,True,False])
    flags['waters'][:] = False
    np.testing.assert_equal(subset(genes,flags,retained),observed)
    flags['intron'][2] = True
    with pytest.raises(AssertionError):
        subset(genes,flags,retained)
