from pathlib import Path
import numpy as np
import pytest
from scripts import systems_protein_rates_issue as issue


def test_eligibility_guard_blocks_all_mclean_protein_measurements():
    assert issue.digest(issue.ROOT/issue.CODE[0])==issue.PLAN
    files=issue.sources(Path('/original'))
    audit=issue.guard(files,Path('/out'))
    for path in files.values():
        audit('open',(str(path),))
    for path in ['/original/2026-12-18-systems-protein-reference/score_only/protein.npz',
                 '/original/2026-12-18-systems-manchester/score_only/E-MTAB-9881.npz',
                 '/original/2026-12-18-systems-late-reference/score_only/GSE14987.npz',
                 '/original/2026-12-18-systems-proteostasis/issued/full.npz',
                 '/another/score_only/GSE282654.npz','/x/reporter.tsv']:
        with pytest.raises(PermissionError):
            audit('open',(path,))


def test_basal_mass_agreement_and_exclusions():
    genes=np.array(['A','B','C'])
    basal=np.array([5.,np.nan,8.])
    rows = [('A',5.,12.),('B',1.,4.),('C',8.,3.)]
    args = (genes,basal,np.array([10.,np.nan,np.nan]),np.array([6.,np.nan,np.nan]))
    mass=issue.mass_vector(rows,*args)
    np.testing.assert_array_equal(mass,[60.,0.,24.])
    for invalid in [rows+[rows[0]],rows[1:],rows[:-1]+[('C',7.,3.)],[('A',5.,10.)]+rows[1:]]:
        with pytest.raises(ValueError):
            issue.mass_vector(invalid,*args)
