from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from neural_yale_score import local_effects


def test_local_effects_align_targets_and_subtract_same_lane_controls():
    archive=dict(targets=np.array(['B','NT','A']),genes=np.array(['G']),means=np.array([[8.],[2.],[5.]]))
    np.testing.assert_array_equal(local_effects(archive,['A','B'],['G']),[[3.],[6.]])
