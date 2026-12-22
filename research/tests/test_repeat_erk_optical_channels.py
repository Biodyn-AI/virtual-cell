import numpy as np
from repeat_erk_optical_channels import optical_changes, selected_tracks


def test_equal_compartment_scaling_has_no_ratio_effect():
    nuc = np.array([[8.0, 8.0, 8.0, 4.0], [1, 1, 1, 0.0]])
    ring = np.array([[16.0, 16.0, 16.0, 8.0], [1, 1, 1, 2.0]])
    valid, n, r, cn = optical_changes(nuc, ring)
    assert valid.tolist() == [True, False]
    np.testing.assert_array_equal([n[0], r[0], cn[0]], [1.0, -1.0, 0.0])


def test_publisher_selected_ids_stay_attached_to_the_correct_field():
    text = """if strcmpi(params.dataset, 'Main20Rep')
        if strcmpi(params.stage_position, 'StagePos1')
        nuclei_selected= [9 31];
        elseif strcmpi(params.stage_position, 'StagePos2')
        nuclei_selected = [2 3 ];
        elseif strcmpi(params.dataset, 'Main15Rep')
        if strcmpi(params.stage_position, 'StagePos1')
        nuclei_selected = [3 5];
    """
    assert selected_tracks(text)["Main20Rep_StagePos1"] == {9, 31}
    assert selected_tracks(text)["Main15Rep_StagePos1"] == {3, 5}
