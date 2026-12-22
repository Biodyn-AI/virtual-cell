import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from count_warning import prefix, future_loss, budget_metrics, dose_features, other_screens


def test_future_and_off_grid_observations_cannot_affect_origin_or_peers():
    times = np.arange(0., 80., 3.)
    counts = 30 + times
    before = prefix(times, counts, 32)
    counts[times > 30] = 10000
    after = prefix(times, counts, 32)
    assert before == after
    assert before["origin"] == 30 and before["eligible"]
    curves = [(1., times, 30 + times), (4., times, counts)]
    a = dose_features(curves, 1., 30, [(0., times, counts)])
    counts[times > 30] = 0
    assert a == dose_features(curves, 1., 30, [(0., times, counts)])


def test_prior_drop_suspends_even_a_recovered_well_and_endpoints_have_support():
    t = np.arange(0., 80., 4.)
    y = 60 + t
    y[2] = 30
    assert not prefix(t, y, 32)["eligible"]
    y[t >= 56] = 20
    assert future_loss(t, y, 32, 92)
    gapped = (t <= 40) | (t >= 64)
    assert future_loss(t[gapped], y[gapped], 32, 92) is None


def test_ties_do_not_reward_input_order_or_exceed_capacity():
    a = budget_metrics([.1] * 20, [True] * 4 + [False] * 16)
    assert a["precision10"] == pytest.approx(.2)
    assert a["recall10"] == pytest.approx(.1)
    assert a == pytest.approx(budget_metrics([.1] * 20, [False] * 16 + [True] * 4))


def test_entire_receiving_screen_and_aliases_held_from_donors():
    rows = [dict(screen=s, drug=d) for s, d in
            (("A","Taxol"),("A","Lapatinib"),("B","Paclitaxel"),("C","Imatinib mesylate"))]
    assert other_screens(rows, "A") == [rows[-1]]


def test_strict_prefix_and_independent_confirmation_need_real_measurements():
    from count_warning_confirm import strict_prefix, persists
    t = np.arange(0., 90., 4.)
    y = np.arange(40., 40. + len(t))
    y[7] += 3
    assert not strict_prefix(t, y, 32)
    y[7] -= 3
    assert strict_prefix(t, y, 32)
    y[14] = 20
    assert persists(t, y, 32, 100)
    y[15] = 90
    assert not persists(t, y, 32, 100)
    # At an interpolated endpoint the upper endpoint contributor cannot confirm itself.
    assert persists(t[:15], y[:15], 31, 100) is None


def test_triage_ties_fractional_budget_and_invalid_or_falling_wells():
    from count_warning_triage import priorities
    t = [0., 8., 16., 24., 32.]
    curves = [{"id": "a", "hours": t, "counts": [35, 36, 38, 39, 40]},
              {"id": "b", "hours": t, "counts": [35, 36, 38, 39, 40]},
              {"id": "c", "hours": t, "counts": [35, 38, 44, 51, 60]},
              {"id": "d", "hours": t, "counts": [35, 35, 36, 30, 29]}]
    out = priorities(curves, 32, 1/3)
    assert [r.get("review_fraction") for r in out] == [.5,.5,0.,None]
    with pytest.raises(ValueError,match="ordered"):
        priorities([dict(curves[0], hours=[0., 16., 8., 24., 32.])], 32, .1)


def test_replica_growth_excludes_the_target_and_later_measurements():
    from count_warning_controls import replica_growth
    t=np.arange(0.,60.,4.)
    y=25+t
    group=[("target",t,25+2*t),("peer",t,y)]
    measured=replica_growth(group,"target",32)
    assert measured==pytest.approx(np.log2((25+32+1)/(25+16+1)))
    y[t>32]=1
    assert replica_growth(group,"target",32)==measured
    assert replica_growth(group[:1],"target",32) is None


def test_physical_wells_preserve_replicates_and_average_duplicate_exporter_rows():
    from count_warning_replication import physical_series
    def entry(well, time, value):
        return {"Small Molecule Name":"Taxol","Assay Plate":"p", "Small Mol Concentration (uM)":"0.4",
                "Assay Well":well,"Time Point (hr)":time,"Total Cell Count After Treatment":value}
    curves=physical_series([entry("B1","0","50"),entry("B1","0","52"),entry("B1","8","60"),
                            entry("B2","0","48"),entry("B2","8","53")],1408)
    assert len(curves)==2
    assert list(curves["1408/p","MCF10A","Paclitaxel",.4,"B1"][1])==[51.,60.]


def test_replicate_cli_uses_falling_peers_and_excludes_unmatched_targets():
    from count_warning_triage import priorities
    t=[0.,8.,16.,24.,32.]
    group=[{"id":"a","replicate_group":"same","hours":t,"counts":[40,41,42,43,44]},
           {"id":"peer","replicate_group":"same","hours":t,"counts":[40,40,41,35,28]},
           {"id":"single","replicate_group":"solo","hours":t,"counts":[40,41,42,43,44]}]
    out=priorities(group,32,1.,use_replicates=True)
    assert out[0]["review_fraction"]==1.
    expected=.5*(np.log2(45/43)+np.log2(29/42))
    assert out[0]["ranking_growth_log2_16h"]==pytest.approx(expected)
    assert "review_fraction" not in out[1] and "review_fraction" not in out[2]


def test_sentinel_requires_an_actual_higher_dose_and_growing_replicates():
    from count_warning_sentinel import sentinel_growth, first_crossing
    assert sentinel_growth(.2,.1,-.3,True)==pytest.approx(-.05)
    assert sentinel_growth(.2,.1,-.3,False)==pytest.approx(.15)
    assert sentinel_growth(.2,-.1,-.3,True)==pytest.approx(.05)
    t=np.array([0.,8.,16.,24.,32.,40.])
    y=np.array([50.,60.,70.,69.,47.,60.])
    assert first_crossing(t,y,16.,70.)==[8.,16.]
