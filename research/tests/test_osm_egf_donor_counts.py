from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_osm_egf_donor_counts import supported


def test_day_and_ligand_coverage_require_all_six_physical_libraries():
    counts={"PBS":[[12,11,10],[2,9,8]],"OSM":[[10,20,40],[30,30,30]],"EGF":[[2,20,30],[50,50,50]]}
    assert supported(counts,"OSM",0,10)
    assert not supported(counts,"OSM",1,10)
    assert not supported(counts,"EGF",0,10)
