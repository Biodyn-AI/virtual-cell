import numpy as np
from repeat_p21_paired_radiation_movie import paired_similarity


def test_paired_optical_assignment_recovers_known_source_and_orientation():
    rng=np.random.default_rng(42);red=rng.normal(size=(4,16));green=rng.normal(size=(4,16));p21=np.vstack([rng.normal(size=(4,16)),red*3+12]);p53=np.vstack([rng.normal(size=(4,16)),green+31]);found=paired_similarity(red,green,p21,p53)
    assert found['matched_source_column']==[4,5,6,7]
    assert min(found['matched_minimum_correlation'])>.999
