"""Both protein moieties must retain their basal balance after slowing complex clearance."""
import pytest
from vhcell.bound_eif4ebp1 import balance_scales


def test_complex_loss_scale_and_two_birth_compensations_preserve_net_flux():
    scales = balance_scales(complex_loss=8.,other_loss=2.,desired_loss=4.,birth_bp=10.,birth_eif=20.)
    assert scales == pytest.approx({'complex_loss':0.25,'EIF4EBP1_birth':0.4,'EIF4E_birth':0.7})


@pytest.mark.parametrize('desired,eif', [(1.,20.),(12.,20.),(4.,5.)])
def test_rejects_impossible_protection_or_partner_birth(desired,eif):
    with pytest.raises(ValueError):
        balance_scales(complex_loss=8.,other_loss=2.,desired_loss=desired,birth_bp=10.,birth_eif=eif)


def test_rna_comparison_uses_measurable_genes_in_every_model():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from simulate_bound_eif4ebp1 import common_rna_folds
    def cases(a,b):
        return {'EGF':{'RNA_24h_nM':{'G':a,'H':b}},'vehicle':{'RNA_24h_nM':{'G':1.,'H':1.}}}
    observed=common_rna_folds({'parent':cases(2.,1.),'protected':cases(4.,1e-18)},{'G':1.,'H':2.})
    assert observed['genes']==['G']
    assert observed['mean_absolute_log2_error']=={'parent':0.,'protected':1.,'constant':1.}
