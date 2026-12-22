"""Retrospective one-point observation model for Gross MCF10A phospho-MET and ERK."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from score_gross_rppa_erk import HOURS, MATRIX_SHA256, MATRIX_SIZE, MATRIX_URL

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "hgf_met_forecast": "c08b4d592d6b16067ed44db043bec48cc4554cccf885461aed0fa06cc8746c58",
    "hgf_met_observation": "1fad1472c1e02c3bd784ffe056032f1d7bc40d8d30fc658d56dce7e0cc7061d4",
    "dusp6_hgf_forecast": "2e79bba61802c41d6dd5fe6a1883674acedd1060ab72ed0eac266e42dcad4d44",
    "dusp6_hgf_observation": "0c782520617fdde3b2bd7274972bb6d231c73d3aa473e2afbecd0430293a6ad2",
    "dusp6_feedback": "32851ac871c9ad14379d3e1f2ab5cf1f037376194437f4a55fa14468f50d3176",
    "gross_rppa_erk_score": "a11eea5c24a9cb90e904c61db2171d428a5c8ce8897085c7009a713c606fe6bb",
}


def fit_background(treated, control, ratio):
    if not all(map(math.isfinite, (treated,control,ratio))) or min(treated, control)<0 or ratio<=0:
        raise ValueError("Invalid input to observation map")
    low, high = ratio*0.99,ratio*1.01
    if low<=1<=high:
        raise ValueError("One-percent ratio perturbation crosses the unit-ratio pole")
    def infer(r):
        return (treated-r*control)/(r-1)
    offset = infer(ratio)
    limits = sorted((infer(low),infer(high)))
    if min(offset,*limits)<0 or not all(map(math.isfinite, (offset,*limits))) or control+offset<=0:
        raise ValueError("No stable nonnegative offset under a one-percent ratio perturbation")
    return dict(B_nM_equivalent=offset,HGF_1h_nM=treated,PBS_1h_nM=control,observed_1h_fold=ratio,
                B_under_one_percent_ratio_change=limits)


def evaluate(treated, vehicle, measured_treated, measured_vehicle, background, *, transfer, native_floor):
    if any(len(a)!=len(HOURS) or not all(map(math.isfinite,a))
           for a in (treated,vehicle,measured_treated,measured_vehicle)):
        raise ValueError("Five finite timepoints required")
    # HGF at 1 h calibrates B. All five EGF contrasts are transfer observations.
    assessments = {}
    for endpoint, numerator, denominator, log_a, log_b, start in (
            ("paired",treated,vehicle,measured_treated,measured_vehicle,0 if transfer else 1),
            ("HGF_or_EGF_shape",treated,[treated[0]]*5,measured_treated,[measured_treated[0]]*5,1),
            ("PBS_shape",vehicle,[vehicle[0]]*5,measured_vehicle,[measured_vehicle[0]]*5,1)):
        truth = [x-y for x,y in zip(log_a,log_b)]
        pred = [math.log2((x+background)/(y+background)) for x,y in zip(numerator,denominator)]
        native = [math.log2(x/y) if min(x,y)>native_floor else None for x,y in zip(numerator,denominator)]
        # Start transfer persistence at the common pretreatment ratio; subsequently
        # it gets the preceding measured contrast. This benchmark uses additional data.
        previous = [0.,*truth[:-1]][start:]
        truth,pred,native = truth[start:],pred[start:],native[start:]
        def errors(series):
            return mean(abs(a-b) for a,b in zip(series,truth)) if None not in series else None
        assessments[endpoint] = dict(hours=list(HOURS[start:]),observed_fold=[2**v for v in truth],
              offset_fold=[2**v for v in pred],no_background_fold=[None if v is None else 2**v for v in native],
              previous_measurement_fold=[2**v for v in previous],
              mae_log2=dict(offset=errors(pred),no_background=errors(native),flat=errors([0.]*len(truth)),
                            previous_measurement=errors(previous)))
    return assessments


def main():
    inputs = {}
    for name, digest in PINS.items():
        blob = (ROOT/"results"/(name+".json")).read_bytes()
        if sha256(blob).hexdigest()!=digest:
            raise ValueError("Changed source: "+name)
        inputs[name] = json.loads(blob)
    with urlopen(MATRIX_URL,timeout=45) as response:
        body = response.read(MATRIX_SIZE+1)
    if len(body)!=MATRIX_SIZE or sha256(body).hexdigest()!=MATRIX_SHA256:
        raise ValueError("RPPA matrix seal mismatch")
    rows = list(csv.DictReader(io.StringIO(body.decode(),newline=""), strict=True))
    met, hgf, egf = (inputs[n] for n in ("hgf_met_forecast","dusp6_hgf_forecast","dusp6_feedback"))
    if len({x["variant_sha256"] for x in (met,hgf,egf)})!=1 or hgf["hours"]!=list(HOURS) or met["hours"]!=[0,*HOURS]:
        raise ValueError("Variant identity or timing mismatch")
    volume = met["cytoplasm_L"]
    def erk_hgf(dose):
        case, = (c for c in hgf["reporter_trajectories"] if c["model"]=="feedback" and c["HGF_nM"]==dose)
        return [a/volume for a in case["D_nmol"][1:]]
    def erk_egf(dose):
        case, = (c for c in egf["cases"] if c["dose_nM"]==dose)
        return [case["D_nmol"][case["minutes"].index(60*h)]/volume for h in HOURS]
    epbs, hpbs = erk_egf(0.),erk_hgf(0.)
    if not all(math.isclose(a,b,rel_tol=1e-5) for a,b in zip(epbs,hpbs)):
        raise ValueError("Independent ERK vehicle simulations disagree")
    report = dict(source_sha256=PINS,matrix_sha256=MATRIX_SHA256,variant_sha256=hgf["variant_sha256"],
                  equivalent_volume_L=volume,calibration="HGF/PBS 1h only; retrospective",
                  row_summaries={})
    for label, row_name, h_t, h_c, floor in (
            ("pMET","P-Met_pY1234_Y1235",met["cases"]["HGF_tight"]["pMET_nM"][1:],
             met["cases"]["PBS_tight"]["pMET_nM"][1:],met["sum_coordinate_absolute_tolerance_nM"]),
            ("pERK","MAPK_pT202_Y204",erk_hgf(hgf["primary_HGF_nM"]),hpbs,0.)):
        row, = (r for r in rows if r["antibody"]==row_name)
        def signals(arm):
            return [float(row[f"{arm}_{h}"]) for h in HOURS]
        obs_h, obs_c = signals("HGF"),signals("PBS")
        trained = fit_background(h_t[0],h_c[0],2**(obs_h[0]-obs_c[0]))
        b = trained["B_nM_equivalent"]
        trained["B_nmol_equivalent"] = b*volume
        expected = (inputs["hgf_met_observation"]["scores"]["paired"]["observed_log2"] if label=="pMET"
                    else inputs["dusp6_hgf_observation"]["pERK_log2_HGF_minus_PBS"])
        if not all(math.isclose(a-c,e,abs_tol=1e-12) for a,c,e in zip(obs_h,obs_c,expected)):
            raise ValueError("Recorded HGF target disagreement")
        summary = dict(calibration=trained,HGF=evaluate(h_t,h_c,obs_h,obs_c,b,transfer=False,native_floor=floor))
        if label=="pERK":
            obs_e = signals("EGF")
            expected = [p["observed_log2"] for p in inputs["gross_rppa_erk_score"]["timepoints"]]
            if not all(math.isclose(a-c,e,abs_tol=1e-12) for a,c,e in zip(obs_e,obs_c,expected)):
                raise ValueError("Recorded EGF target disagreement")
            summary["EGF"] = evaluate(erk_egf(1.56),epbs,obs_e,obs_c,b,transfer=True,native_floor=floor)
        report["row_summaries"][label] = summary
    with (ROOT/"results/rppa_shared_background.json").open("x") as stream:
        json.dump(report,stream,separators=(",",":"),allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
