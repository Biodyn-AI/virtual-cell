import numpy as np
import pytest
from scripts.systems_renewal_issue import protected, read_rna, packet, clock


def test_no_assay_or_alternate_program_access(tmp_path):
    permitted = tmp_path/'Boston.npz'
    guard = protected({'Boston':permitted},tmp_path/'Boston')
    guard('open',(str(permitted),))
    for filename in ['score_only/Boston.json','EMBL.npz','Boston.xls','/Volumes/EXTERNAL_USB/a.txt']:
        with pytest.raises(PermissionError):
            guard('open',(str(tmp_path/filename),))


def test_rna_requires_matching_gene_roster_and_mask():
    genes = np.array(['D','E','F'])
    donor = dict(genes=genes,minutes=np.array([1440]),log2fc=np.array([[.4],[np.nan],[.6]]),
                 valid=np.array([[True],[False],[True]]))
    assert np.isnan(read_rna(donor,genes)[1])
    with pytest.raises(ValueError):
        read_rna(donor,genes[::-1])
    donor['valid'][1] = True
    with pytest.raises(ValueError):
        read_rna(donor,genes)


def test_native_clock_cannot_change_or_be_filled_twice():
    donors = np.array([3.,np.nan,np.nan])
    combined = np.array([3.,4.,np.nan])
    np.testing.assert_array_equal(clock(donors,combined,6.),np.array([3.,4.,6.]))
    for val in (np.nan,-4.,5.):
        combined[0] = val
        with pytest.raises(ValueError):
            clock(donors,combined,6.)


def test_forecast_packet_finite_and_validated():
    valid = np.array([1,0,1],bool)
    bank = {'z':np.array([1.,0.,3.])}
    assert packet(bank,valid).shape==(1,3)
    for v in (1.,np.nan):
        bank['z'][1] = v
        with pytest.raises(ValueError):
            packet(bank,valid)
