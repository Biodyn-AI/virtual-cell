from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_loading_normalized_blot_keeps_an_indistinguishable_reference_unquantified():
    from score_integrin_egf_blot import lane_signal, normalized_fold
    image = np.full((30,40),205.,dtype=float)
    image[12:16,3:13] -= 10
    image[12:16,22:32] -= 20
    ref = lane_signal(image,3,13,12,16,(6,10),(18,22))
    stimulated = lane_signal(image,22,32,12,16,(6,10),(18,22))
    assert normalized_fold(ref,stimulated,ref,ref)==pytest.approx(2.)
    blank = lane_signal(image,14,20,12,16,(6,10),(18,22))
    assert normalized_fold(blank,stimulated,ref,ref) is None
