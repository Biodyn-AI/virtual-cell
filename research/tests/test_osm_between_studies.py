from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_osm_between_studies import transfer


def test_receiver_never_contributes_to_fits_and_missing_source_predicts_constant():
    donors={"Gross":{"A":.4,"B":1.0},"bulk":{"A":.8},"single":{"A":-12,"B":20}}
    first=transfer(donors,"single",donors["single"])
    donors["single"]={"A":220,"B":40}
    again=transfer(donors,"single",donors["single"])
    assert first==again
    assert first["common"]=={"A":[.4],"B":[0.]}
