import pytest

from repeat_erk_akt_original_roster import availability


def test_future_loss_leaves_issue_roster_unchanged():
    nuclei = ["ImageNumber,ObjectNumber,TrackObjects_Label_3\n",
              "1,1,7\n", "1,2,8\n", "11,1,7\n", "11,2,8\n", "21,1,7\n"]
    cytoplasm = ["ImageNumber,Parent_Nuclei\n",
                 "1,1\n", "1,2\n", "11,1\n", "11,2\n", "21,1\n"]
    report = availability(nuclei, cytoplasm)
    assert report["first_and_issue_unique_tracks"] == 2
    assert report["of_those_linked_at_later_frame"] == 1


def test_ambiguous_parent_rejected_instead_of_averaging_cells():
    nuclei = ["ImageNumber,ObjectNumber,TrackObjects_Label_3\n", "1,1,7\n"]
    cyto = ["ImageNumber,Parent_Nuclei\n", "1,1\n", "1,1\n"]
    with pytest.raises(ValueError, match="Duplicate"):
        availability(nuclei, cyto)
