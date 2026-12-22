"""Freeze the day-eight TGF-only forecasts for transport to the irradiated cultures."""
import argparse
from pathlib import Path

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_berkeley_eight_day import FROZEN as ORIGINAL

FROZEN=RESULTS/"tgfb_berkeley_radiation_forecast.json.gz"
PLAN=RESULTS.parent/"docs/TGFB_BERKELEY_RADIATION_PLAN.md"
HALLMARK="HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"
NAMES={"GSM203978":"TGFBd8_12","GSM203979":"IRTGFBd8_23","GSM203980":"IR2Gyd8_22",
       "GSM203981":"IRTGFBd8_21","GSM203982":"IR2Gyd8_21","GSM203983":"IRTGFBd8_13",
       "GSM203984":"IR2Gyd8_12","GSM203985":"IRTGFBd8_11","GSM203986":"IR2Gyd8_11",
       "GSM203987":"TGFBd8_23","GSM203988":"sham_23","GSM203989":"TGFBd8_22",
       "GSM203990":"sham_22","GSM203991":"TGFBd8_13","GSM203992":"sham_21"}


def freeze(hallmarks):
    require(sha(ORIGINAL)=="d8bbb796900b6a3b3c8e657688d62fd6827d974774cd2ff6c565e927387113a8"
            and sha(hallmarks)=="f22066af72e215ccb7b89d88e492c07e1eef17534c2ca7b0f9902cfecbbdd8e9","Changed forecast or hallmark")
    genes,=[row.split("\t")[2:] for row in hallmarks.read_text().splitlines() if row.split("\t")[0]==HALLMARK]
    require(len(genes)==len(set(genes))==200,"Unexpected canonical gene set")
    original=read_json(ORIGINAL)
    return dict(predictions=original["predictions"],remainder=original["remainder"],changed=original["changed"],
                ids=original["ids"],hallmark=genes,hallmark_expected_direction="positive",interaction_prediction_log2=0.,
                samples=NAMES,source_sha256={p.name:sha(p) for p in (ORIGINAL,PLAN,Path(__file__),hallmarks)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hallmarks",type=Path)
    candidate=freeze(parser.parse_args().hallmarks)
    if FROZEN.exists():
        require(read_json(FROZEN)==candidate,"Existing registered forecast differs")
    else:
        save(FROZEN,candidate)
    print(sha(FROZEN))
