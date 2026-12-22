"""Audit the thirteen-study coupled cell and freeze its early Houston RNA predictions."""
import gzip
from hashlib import sha256

from review_tgfb_lab_consensus_model import changed_births
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_emt_myc_native import arm_difference
from score_tgfb_six_day_native import compare_grades
from simulate_ieg_translation_metabolism import audit_laws, EXTRA_REACTIONS
from simulate_tgfb_six_day_native import AUGMENTED_SEAL, native_model


def review():
    _,parent,old_births,_ = native_model("consensus",myc_emt=True)
    _,candidate,new_births,roster = native_model("augmented",myc_emt=True)
    exported = ROOT/"models/MCF10A-TGF-augmented.xml.gz"
    require(gzip.decompress(exported.read_bytes()) == candidate.encode(), "SBML export mismatch")
    changed = changed_births(parent,candidate,old_births,new_births)
    require(audit_laws(candidate) == audit_laws(parent) and
            audit_laws(candidate,EXTRA_REACTIONS) == audit_laws(parent,EXTRA_REACTIONS),
            "Changed one of the funded translation laws")
    parent_path = RESULTS/"tgfb_eight_day_native_consensus_emt_myc_tight.json.gz"
    reference = read_json(parent_path)
    paths = [RESULTS/f"tgfb_six_day_native_augmented_emt_myc_{grade}.json.gz" for grade in ("tight","standard")]
    tight,standard = map(read_json, paths)
    require(tight["sbml_sha256"] == standard["sbml_sha256"] == sha256(candidate.encode()).hexdigest()
            and tight["amplitude_forecast_sha256"] == standard["amplitude_forecast_sha256"] == AUGMENTED_SEAL
            and tight["chain_costs"] == standard["chain_costs"] == reference["chain_costs"]
            and len(tight["chain_costs"]) == 9, "Full model disagrees with the sealed production rule")
    n = len(tight["minutes"])
    control = arm_difference(tight["arms"]["0"], reference["arms"]["0"], n)
    require(tight["minutes"] == reference["minutes"][:n] and control < .002, "Vehicle changed")
    early = {d:{g:tight["rna_log2"][g][tight["minutes"].index(1440*d)] for g in sorted(roster)}
             for d in (1,2,3)}
    return dict(gene_forecasts=early, changed_birth_reactions=changed, all_other_SBML_identical=True,
                funded_translation_reactions=9, vehicle_relative_difference=control, solver=compare_grades(tight,standard),
                export_sha256=sha(exported),run_sha256={p.name:sha(p) for p in paths},parent_sha256=sha(parent_path),
                reduced_sha256=AUGMENTED_SEAL,plan_sha256=sha(ROOT/"docs/TGFB_AUGMENTED_NATIVE_PLAN.md"))


if __name__ == "__main__":
    save(RESULTS/"tgfb_augmented_native_forecast.json.gz",review())
