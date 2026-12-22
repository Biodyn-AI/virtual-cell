from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_egf_lab_consensus import common_response


def test_shared_response_is_supported_by_every_in_range_donor():
    assert common_response([.2,.8,-.1])==0
    assert common_response([-.8,-.4])==-.4
    assert common_response([.6,.8,.9])==.6
    assert common_response([.8])==0
