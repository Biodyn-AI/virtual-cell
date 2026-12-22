from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_held_wells_are_excluded_even_with_another_field_name():
    from score_field_growth_forecast import donors

    fields = {"target": {"group_id":"day1/A1","magnification":20},
              "sister": {"group_id":"day1/A1","magnification":20},
              "other": {"group_id":"day1/B1","magnification":20},
              "stressed": {"group_id":"day2/B1","magnification":10}}
    assert donors("target", fields, "same_condition") == ["other"]
    assert donors("target", fields, "cross_condition") == ["stressed"]


def test_new_well_freeze_predicts_ratios_and_never_uses_the_held_well_as_a_donor(tmp_path):
    import pytest
    from fucci_division_forecast import fingerprint
    from lineage_clock import save
    from lfct_next_well import freeze

    paths = [tmp_path / (s+".json.gz") for s in ("target","donors","labels","external")]
    def field(group):
        return {"group_id":group,"magnification":20,"hours":[0,12,24],"counts":[3,5,8]}
    targets = {"target_hours":[36,48],"fields":{"A1":field("A1")}}
    sources = {"target_hours":[36,48],"fields":{str(i):field(str(i)) for i in range(6)}}
    save(paths[0],targets)
    save(paths[1],sources)
    save(paths[2],{"target_hours":[36,48],"prefix_sha256":fingerprint(paths[1]),
                   "fields":{k:{"observed":[12,16]} for k in sources["fields"]}})
    save(paths[3],{"attenuation":.6})
    assert freeze(*paths)["fields"]["A1"]["predictions"]["held_median_ratio"] == [12.,16.]
    targets["fields"]["A1"]["group_id"]="0"
    save(paths[0],targets)
    with pytest.raises(ValueError,match="separate"):
        freeze(*paths)
