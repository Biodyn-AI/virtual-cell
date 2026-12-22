"""Audit physical nucleotide funding, stoichiometry and solver agreement in the 48-hour experiment."""
from pathlib import Path
import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from vhcell import glycolysis_minute_reference_v1 as core


def net_exchange(initial, final, chain_moles, costs, volume):
    require(chain_moles.keys() == costs.keys() and volume > 0, "Incompatible chain costs or compartment")
    # In the core the reversible kinase is the sole reaction producing NTP.
    gross_use = sum(n*costs[g]["GTP_to_GDP"] for g,n in chain_moles.items())/volume
    return final-initial+gross_use


def inspect_arm(arm, baseline, names, costs, volume):
    require(arm["rna_nM"] == baseline["rna_nM"] and arm["protein_nmol"] == baseline["protein_nmol"],
            "Resource sensitivity changed the one-way molecular trajectory")
    audit = arm["audit"]
    states = np.asarray(arm["metabolic_states"])
    clocks = audit["metabolic_minutes"]
    require(states.shape == (len(clocks),37) and np.isfinite(states).all() and states.min() >= 0,
            "Nonphysical funded trajectory")
    stop = audit["reserve_crossing_minutes"]
    require((stop is None and clocks[-1] == 2880) or (stop == clocks[-1] and stop < 2880 and
            abs(states[-1,names.index("NTP")]-1.e-9) < 1.e-12), "Invalid physical terminal event")
    initial, final = states[0], states[-1]
    ntp = names.index("NTP")
    meters = {g:final[names.index(g+"_meter")]-initial[names.index(g+"_meter")] for g in costs}
    return dict(last_funded_minute=clocks[-1], reserve_crossing=stop, initial_ntp_M=initial[ntp], final_ntp_M=final[ntp],
                net_ndpk_transfer_M=net_exchange(initial[ntp],final[ntp],meters,costs,volume), final_atp_M=final[names.index("ATP")],
                max_meter_relative_error=max(audit["max_meter_relative_error"].values()),
                max_pool_drift_M=max(r["max_abs_drift_M"] for r in audit["conservation"].values()))


def review():
    row = core.STOICHIOMETRY[core.STATE_NAMES.index("NTP")]
    require({k:v for k,v in zip(core.RATE_NAMES,row) if v} == {"NDPK":1}, "Unaccounted source or sink of NTP")
    summaries, receipts, gaps = {}, {}, []
    for sites in [1000,10000,100000,1000000]:
        summaries[str(sites)] = {}
        for program in ("direct","persistent"):
            grades = {}
            for grade in ("tight","standard"):
                p = RESULTS/f"tgfb_ndpk_{sites}_{program}_{grade}.json.gz"
                baseline = RESULTS/f"tgfb_coexposure_{program}_{grade}.json.gz"
                treated, nominal = read_json(p),read_json(baseline)
                receipts.update({q.name:sha(q) for q in (p,baseline)})
                configuration = treated["prepared_audit"]["ndpk"]
                require(configuration["sites_per_cell"] == sites and treated["sbml_sha256"] == nominal["sbml_sha256"],
                        "Wrong capacity or signed signaling model")
                arms = {}
                for k,arm in treated["arms"].items():
                    require(arm["audit"]["ndpk"] == configuration, "Different enzyme activity in treatment and preparation")
                    arms[k] = inspect_arm(arm,nominal["arms"][k],treated["state_names"],treated["chain_costs"],
                                          configuration["compartment_L"])
                grades[grade] = arms
            for k,arm in grades["tight"].items():
                other = grades["standard"][k]
                gaps.append(abs(arm["last_funded_minute"]-other["last_funded_minute"]))
                require(gaps[-1] < .01 and abs(arm["final_ntp_M"]-other["final_ntp_M"]) < 1e-8 and
                        abs(arm["net_ndpk_transfer_M"]-other["net_ndpk_transfer_M"]) < 1e-8,
                        "Numerical grades disagree on nucleotide funding")
                require(max(v[k]["max_meter_relative_error"] for v in grades.values()) < 5e-5 and
                        max(v[k]["max_pool_drift_M"] for v in grades.values()) < 1e-9, "Conservation or meter failure")
            summaries[str(sites)][program] = grades["tight"]
    return dict(arms=summaries, max_grade_clock_difference_minutes=max(gaps), source_sha256=receipts,
                reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    save(RESULTS/"mcf10a_ndpk_funding_transfer.json.gz",review())
