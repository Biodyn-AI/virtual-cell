import numpy as np
from repeat_mass_continuation_blend_review import reconstruct


def test_fixed_component_substitution_preserves_method_weights_and_recipient_sites():
    names = ["tree", "boost", "physical", "all_landmarks/ablation/without_motion"]
    values = np.array([[0.1, 0.3], [0.2, 0.4], [0.6, 0.5], [0.4, 0.4]])
    mix = {
        "physical_plus_empirical/half_local": {
            "Utah": {"tree": 0.2, "boost": 0.3, "physical": 0.5},
            "York": {"tree": 0.1, "boost": 0.2, "physical": 0.7},
        }
    }
    sites = np.array(["Utah", "York"])
    p = reconstruct(
        "replace_physical_motion/fixed_half_local",
        mix,
        names,
        values,
        sites,
        "physical",
    )
    np.testing.assert_allclose(p, [0.28, 0.39])
