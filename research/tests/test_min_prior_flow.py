from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from math import isclose
from min_prior_flow import rules, aggregate


def test_previous_interval_count_and_rate_are_distinct_and_donor_wells_are_equal():
    # First well has 10% net flow and second has 0%, despite its very different size.
    donor={"w1":[(40,2),(60,8)], "w2":[(500,1),(500,-1)]}
    f=rules(200,100,-5,donor)
    assert isclose(f["other_wells"],10)
    assert f["previous_net"]==-5
    assert f["previous_rate"]==-10
    assert isclose(f["half"],2.5)


def test_then_score_sums_two_fields_before_taking_absolute_error():
    fields=[dict(truth=20, flow_truth=4, flow={"half":6}, counts={"CDK2|half":22}),
            dict(truth=40, flow_truth=-4, flow={"half":-6}, counts={"CDK2|half":38})]
    a=aggregate(fields)
    assert a["truth"]==a["counts"]["CDK2|half"]==60
    assert a["flow_truth"]==a["flow"]["half"]==0
