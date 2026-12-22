from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_osm_native_proteins import certify_pool


def test_rejects_unannotated_positive_birth_and_shared_translations():
    rates = {"vTLA":{"free":1}, "bind":{"free":-1,"complex":1}, "decay":{"complex":-1}}
    assert certify_pool({"free":1,"complex":1}, rates, {"vTLA":"A"}) == ("A", ["vTLA"], [])
    rates["unaccounted"]={"complex":1}
    assert certify_pool({"free":1,"complex":1},rates,{"vTLA":"A"})[2] == ["unaccounted"]
    rates["vTLB"]={"complex":1}
    assert certify_pool({"free":1,"complex":1},rates,{"vTLA":"A","vTLB":"B"})[0] is None
