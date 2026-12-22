from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_fractional_loss_at_substrate_starvation_and_forward_flux_saturation():
    from simulate_pfk_cdk2_coupling import relative_forward_flux, promoter_factor
    ratio=relative_forward_flux(np.array([.2,.1,0.,-.02,.3]),np.full(5,.2))
    assert ratio.tolist()==[1.,.5,0.,0.,1.]
    assert promoter_factor(ratio,.8).tolist()==pytest.approx([1.,.9,.8,.8,1.])
    with pytest.raises(ValueError):
        relative_forward_flux(np.array([.2]),np.array([0.]))


def test_relative_errors_distinguish_grade_accuracy_from_coarser_input_grid():
    from review_pfk_cdk2_coupling import interpolation_errors
    observed={"CDK2_RNA_log2":[0.,-.1,-.2],"all_chain_mol_ratios":{"MYC":[.91,.95],"FOS":[.96,.97]}}
    other={"CDK2_RNA_log2":[0.,-.101,-.201],"all_chain_mol_ratios":{"MYC":[.91,.9503],"FOS":[.96,.9705]}}
    report=interpolation_errors(observed,other)
    assert report["max_CDK2_log2"]==pytest.approx(.001)
    assert report["max_chain_ratio"]==pytest.approx(.0005)
