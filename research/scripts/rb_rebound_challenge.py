"""Freeze and evaluate late phospho-RB forecasts across independent assays."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from decline_balance_source import read_march
from hms48_source import archive_rows, digest
from hms48_source_transfer import match_dose
from lineage_clock import load, save
from rb_rebound_model import activation, expand, transfer, calibrated_changes, native_observer
from rb_rebound_figures import hafner, herrera, DOSES, DRUGS
from rb_time_transfer import HASHES, CHANNELS, FROZEN_SHA, PLATES_SHA, consensus_rounds

QUANTILES = [.1, .25, .5]
CALIBRATION_DOSE = .3


def dose_signal(fit, method, hour, doses):
    rows = fit["all_doses"]["forecasts"][str(hour)]
    grid = sorted(float(k) for k in rows)
    return np.exp2(np.interp(np.log(doses), np.log(grid), [rows[str(d)][method] for d in grid]))


def fit_hill(doses, observed, control):
    def model(p):
        floor, log_mid, slope = p
        return floor + (control - floor) / (1 + (doses / np.exp(log_mid)) ** slope)
    params = least_squares(lambda p:model(p)-observed, [min(control, .05),-1.,1.],
                           bounds=([0.,-10,.1],[max(control,.00001),6,6])).x
    return model(params)


def mcf7(figure, fit):
    drug_doses = np.array(sorted(d for d in DOSES if d > 0))
    output = {}
    for drug in DRUGS:
        donor = "Ribociclib" if drug == "Palbociclib" else "Palbociclib"
        for phase in ("G1","G2"):
            def values(name, hour):
                cells = figure[f"{name}_{hour}_{phase}"]
                return np.array([cells[str(d)]["3"]["positive_fraction"] for d in drug_doses]), cells["0.0"]["3"]["positive_fraction"]
            early, c24 = values(drug,24)
            late, c48 = values(drug,48)
            de, _ = values(donor,24)
            dl, dc48 = values(donor,48)
            r = activation(de,dl,dc48)
            idx = list(drug_doses).index(CALIBRATION_DOSE)
            local = calibrated_changes(early,late,c48,idx)
            methods = {"persistence":early,"vehicle":np.full(len(early),c48),
                       "static_dose_hill":fit_hill(drug_doses,early,c24),
                       "expansion_2x":expand(early,2.),"expansion_slow":expand(early,np.sqrt(2.)),
                       "expansion_fast":expand(early,4.),"donor_recruitment":transfer(early,c48,r),
                       "donor_same_dose":dl,"donor_additive":np.clip(early+dl-de,0,1),
                       "donor_nearest_early":dl[np.argmin(abs(early[:,None]-de),axis=1)],
                       "donor_half_average":.5*(dl+early)}
            if drug == "Palbociclib":
                for m in ("native_scale","native_floor","native_flexible","hill","unit_hill"):
                    methods[m] = native_observer(dose_signal(fit,m,24,drug_doses),dose_signal(fit,m,48,drug_doses),early,c24)
                    methods[m+"_recruitment"] = transfer(methods[m],c48,r)
            calibrated = {"recruitment":transfer(early,c48,local["recruit"]),
                          "shift":np.clip(early+local["add"],0,1), "constant_anchor":np.full_like(early,late[idx]),
                          "persistence":early,"donor_same_dose":dl,
                          "donor_delta_anchor":np.clip(dl + late[idx] - dl[idx],0,1)}
            mask = np.arange(len(early)) != idx
            output[f"{drug}_{phase}"] = dict(doses=drug_doses.tolist(),early=early.tolist(),late=late.tolist(),
                donor=donor,control24=c24,control48=c48,donor_recruitment=r,
                own_recruitment=activation(early,late,c48),
                methods={k:v.tolist() for k,v in methods.items()},
                mae={k:float(np.abs(v-late).mean()) for k,v in methods.items()},
                one_anchor_mae={k:float(np.abs(v[mask]-late[mask]).mean()) for k,v in calibrated.items()})
    return output


def independent_rates(raw):
    panels = [read_march(raw,a) for a in (1408,1409,1410)]
    def rates(drug,dose):
        estimates = defaultdict(list)
        for panel in panels:
            match = match_dose((drug,dose),panel)
            if match is None:
                return {}
            record = defaultdict(list)
            for _,hours,counts in panel[match]:
                for start,end in ((12,24),(24,48)):
                    if hours[0] > start or hours[-1] < end:
                        continue
                    folds = [np.interp(end,hours,counts[:,j])/np.interp(start,hours,counts[:,j]) for j in (0,1)]
                    if folds[1] > 1 and folds[0] > 0:
                        record[str(end)].append(float(np.log(folds[0])/np.log(folds[1])))
            for clock, vals in record.items():
                estimates[clock].append(float(np.mean(vals)))
        return {clock:float(np.mean(vals)) for clock,vals in estimates.items() if len(vals)==len(panels)}
    return rates


def freeze(raw, reference):
    paths = {k:reference/n for k,n in (("fit","rb_response_frozen.json.gz"),("gate","rb_growth_gate_frozen.json.gz"),
                                      ("registration","rb_time_transfer_plates.json.gz"))}
    if digest(paths["fit"]) != FROZEN_SHA or digest(paths["registration"]) != PLATES_SHA:
        raise ValueError("Unexpected input calibration")
    fit, gate = load(paths["fit"]),load(paths["gate"])
    round48 = consensus_rounds(load(paths["registration"]))["48"]
    fig = hafner(raw/"fig5-000.jpg")
    breast = mcf7(fig,fit)
    g1 = breast["Palbociclib_G1"]["own_recruitment"]
    g2 = breast["Palbociclib_G2"]["own_recruitment"]
    transcription = raw/"dundee-fraction-table.json"
    if digest(transcription) != "c2ed5a81554436257c1b2d60dc806a49027b8e0140e5d7aee72c8707051f6829":
        raise ValueError("Unrecognized Dundee counts")
    source = json.loads(transcription.read_text())
    hours = source["hours"]
    dundee = {}
    for name,v in source["percent_pRB_negative"].items():
        q = 1. - np.array(v)/100
        idx24,idx48 = hours.index(24),hours.index(48)
        pred = {"24h_persistence": q[idx24], "12h_trough": q[hours.index(12)],"expand_twice": expand(q[idx24],2.),
                "MCF7_G1_recruitment":transfer(q[idx24],q[0],g1),"MCF7_G2_recruitment":transfer(q[idx24],q[0],g2)}
        peer = "p21KO" if name=="WT" else "WT"
        qp = 1.-np.array(source["percent_pRB_negative"][peer])/100
        pred.update(other_genotype_48h=qp[idx48], other_genotype_delta=np.clip(q[idx24]+qp[idx48]-qp[idx24],0,1),
                    same_day_32h=q[hours.index(32)])
        dundee[name] = {"p24":q[idx24],"observed48":q[idx48],"forecasts":pred}
    rates = independent_rates(raw)
    records = []
    palbo = sorted([r for r in gate["records"] if r["drug"]=="Palbociclib"],key=lambda r:r["dose"])
    for r in gate["records"]:
        drug,dose = r["drug"],r["dose"]
        growth = rates(drug,dose)
        forecasts = []
        for j in range(3):
            early = r["fractions"]["pRB"][j]
            ctrl = 1. - QUANTILES[j]
            row = {"persistence":early,"vehicle":ctrl,"half_vehicle":.5*(early+ctrl),"expansion_2x":expand(early,2.),
                   "MCF7_G1_recruitment":transfer(early,ctrl,g1),"MCF7_G2_recruitment":transfer(early,ctrl,g2)}
            for clock,rate in growth.items():
                fraction = np.clip(ctrl*rate,0,1)
                row["growth_"+clock] = fraction
                row["half_growth_"+clock] = .5*(early+fraction)
            if drug=="Palbociclib":
                doses = [a["dose"] for a in palbo]
                known = np.array([a["fractions"]["pRB"][j] for a in palbo])
                for m in ("native_scale","native_floor","hill","unit_hill"):
                    estimate=native_observer(dose_signal(fit,m,24,doses),dose_signal(fit,m,48,doses),known,
                                             gate["vehicle"]["fractions"]["pRB"][j])[doses.index(dose)]
                    row[m]=estimate
                    row[m+"_recruitment"]=transfer(estimate,ctrl,g1)
            forecasts.append(row)
        records.append(dict(drug=drug,dose=dose,growth_ratio=growth,forecasts=forecasts))
    return dict(mcf7=breast, mcf7_landmarks=fig, dundee=dundee, harvard=records,
                registered_round_zero_based=round48, source_hashes={k:digest(v) for k,v in paths.items()},
                dundee_sha256=digest(transcription), figure_sha256=digest(raw/"fig5-000.jpg"))


def measure_harvard(raw):
    if digest(raw/"LDS-1405.tar.gz") != HASHES[48]:
        raise ValueError("Unknown 48-hour Harvard plate")
    wells = defaultdict(list)
    for r in archive_rows(raw,1405,20306):
        wells[r["DrugName"],float(r["Conc"]),r["well"]].append([float(r[c]) for c in CHANNELS])
    pooled = np.concatenate([np.asarray(v) for k,v in wells.items() if k[0]=="DMSO"])
    cuts = np.quantile(pooled,QUANTILES,axis=0)
    observed = defaultdict(list)
    for (drug,dose,_),cells in wells.items():
        a = np.asarray(cells)
        observed[drug,dose].append(np.array([(a>cut).mean(axis=0) for cut in cuts]))
    return {key:np.mean(v,axis=0) for key,v in observed.items()}


def grade(rows):
    methods = sorted(set.intersection(*(set(row["forecasts"]) for row in rows)))
    drug_names = sorted({r["drug"] for r in rows})
    return {m:float(np.mean([np.mean([abs(r["forecasts"][m]-r["observed"]) for r in rows if r["drug"]==drug])
                             for drug in drug_names])) for m in methods}


def score(raw, frozen, reference):
    observed = measure_harvard(raw)
    rs = frozen["registered_round_zero_based"]
    harvard = {}
    for j,q in enumerate(QUANTILES):
        by_round = {}
        for col in range(7):
            rows = [{"drug":r["drug"],"dose":r["dose"],"observed":float(observed[r["drug"],r["dose"]][j,col]),
                     "forecasts":r["forecasts"][j]} for r in frozen["harvard"]]
            matched = [r for r in rows if "growth_48" in r["forecasts"]]
            by_round[str(col+1)] = dict(all=grade(rows),matched_all=grade(matched),
                    palbociclib=grade([r for r in rows if r["drug"]=="Palbociclib"]),
                    matched_palbo=grade([r for r in matched if r["drug"]=="Palbociclib"]))
            if col == rs:
                by_round[str(col+1)].update(records=rows,matched_pairs=len(matched))
        harvard[str(q)] = by_round
    gt= frozen["mcf7"]["Palbociclib_G1"]["own_recruitment"]
    bt = herrera(raw/"herrera1-000.png")
    blot = {}
    fit=load(reference/"rb_response_frozen.json.gz")
    for variant,vals in bt["C"].items():
        v = {}
        for marker,obs in vals.items():
            early = obs[1]
            if marker == "total_actin":
                continue
            projected = {"24h_persistence":early, "toward_control_half":(1+early)/2,
                         "no_change_vs_initial":1., "MCF7_recruitment":transfer(early,1.,gt)}
            for m in ("native_scale","native_floor","hill","unit_hill"):
                first,second=[dose_signal(fit,m,t,[.5])[0] for t in (24,48)]
                projected[m+"_absolute"]=second
                projected[m+"_anchored"]=early*second/first
            v[marker] = {"observed0_24_48_72":obs,"forecasts":projected,
                         "log2_mae":{m:float(abs(np.log2(pred/obs[2]))) for m,pred in projected.items()}}
        blot[variant]=v
    # Min's released gate is the Otsu high-state statistic, distinct from a vehicle percentile.
    # Its previously reviewed value is reloaded from the independent assay score file.
    min_values = load_min(reference)
    mcf7 = frozen["mcf7"]["Palbociclib_G1"]
    i = mcf7["doses"].index(1.)
    transfers = {"MCF7_48_G1":mcf7["late"][i],"MCF7_24_G1":mcf7["early"][i],
                 **{f"Dundee_{g}_48":row["observed48"] for g,row in frozen["dundee"].items()}}
    return dict(harvard=harvard, registered_round=rs+1, blot=bt, blot_predictions=blot,
                min_transfer=dict(observed=min_values, predictions=transfers,abs_error={m:abs(v-min_values) for m,v in transfers.items()}))


def load_min(reference):
    # Audit the pre-existing gate definition before using its recorded positive fraction.
    src=reference/"rb_external_inhibitors_scores.json"
    unpacked=json.loads(src.read_bytes())
    return unpacked["panels"]["otsu"]["observations"]["CDK46i"]["mean_well_percent"] / 100.


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","score"))
    for name in ("raw","reference","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--frozen",type=Path)
    a=cli.parse_args()
    if a.stage=="freeze":
        report=freeze(a.raw,a.reference)
    else:
        if a.frozen is None or digest(a.frozen)!="00319b3dfd20b1ddb6953cd942809ee8e031de71d4f534e20a7031a75952a160":
            cli.error("Supply the frozen donor predictions")
        report=score(a.raw,load(a.frozen),a.reference)
        report["frozen_sha256"]=digest(a.frozen)
    save(a.output,report)
