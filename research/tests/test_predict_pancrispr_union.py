import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_pancrispr_union import append_source


def test_source_blocks_use_native_and_translated_query_once():
    components={};native=np.array([[1.,2.],[3.,4.]]);shift=np.array([[11.,13.]])
    append_source(components,'published',native,shift)
    np.testing.assert_equal(components['published'],[[1.,2.]])
    np.testing.assert_equal(components['published_output_shift'],[[12.,15.]])
    np.testing.assert_equal(components['published_both_shifts'],[[14.,17.]])
