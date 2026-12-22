"""Separate changes in the observed MCF10A division rate into age composition and within-age rates."""
import argparse
from pathlib import Path

import numpy as np

from lfct_fields import transitions
from lfct_spatial_day4_score import extended
from lfct_spatial_model import digest, read_fields, records
from lineage_clock import save


AGE_LABELS = ["unknown", "under_12h", "12_to_18h", "18_to_24h", "24_to_36h", "36h_or_more"]
STEPS_PER_DAY = 96
INTERVAL_HOURS = .25


def age_strata(born, age_steps):
    """Cells first observed without a documented mother have unknown age regardless of track duration."""
    return np.where(born,1+np.searchsorted([48,72,96,144],age_steps,side="right"),0)


def stats(exposures, divisions_by_age, start_count, end_count, endings, arrivals):
    divisions = sum(divisions_by_age)
    hours = INTERVAL_HOURS*sum(exposures)
    if hours<=0 or end_count-start_count!=divisions+arrivals-endings:
        raise ValueError("Empty exposure or inconsistent population balance")
    return {"start_count":start_count,"end_count":end_count,"tracked_cell_hours":hours,
            "divisions":divisions,"endings":endings,"arrivals":arrivals,"rate":100*divisions/hours,
            "exposure_steps":exposures,"divisions_by_age":divisions_by_age,
            "rate_by_age":[100*d/(INTERVAL_HOURS*n) if n else None for n,d in zip(exposures,divisions_by_age)]}


def daily(counts, events, flow):
    if len(counts)!=4*STEPS_PER_DAY+1:
        raise ValueError("Expected a complete movie through frame 384")
    frame, _, born, age, event = events.T
    strata = age_strata(born,age)
    days = []
    for start in range(0,384,STEPS_PER_DAY):
        stop = start+STEPS_PER_DAY
        keep = (frame>=start)&(frame<stop)
        exposed = np.bincount(strata[keep],minlength=len(AGE_LABELS)).tolist()
        divided = np.bincount(strata[keep & (event==1)],minlength=len(AGE_LABELS)).tolist()
        ends = sum(flow["ends"][start:stop])
        if (sum(exposed)!=sum(counts[start:stop]) or sum(divided)!=sum(flow["division"][start:stop])
                or np.sum(keep & (event==2))!=ends):
            raise ValueError("Lineage histories and independently counted track flows disagree")
        days.append(stats(exposed, divided, counts[start], counts[stop], ends, sum(flow["arrivals"][start:stop])))
    return days


def components(e0,d0,e1,d1):
    # With no exposure on one side, its rate is unidentified. Assign the other
    # day's rate solely for attribution, leaving observed marginal rates intact.
    r0 = np.divide(100*d0, INTERVAL_HOURS*e0, out=np.zeros_like(e0), where=e0>0)
    r1 = np.divide(100*d1, INTERVAL_HOURS*e1, out=np.zeros_like(e1), where=e1>0)
    r0[e0==0] = r1[e0==0]
    r1[e1==0] = r0[e1==0]
    w0, w1 = e0/e0.sum(), e1/e1.sum()
    mix = (w1-w0)*(r0+r1)/2
    within = (w0+w1)*(r1-r0)/2
    delta = r1@w1 - r0@w0
    if not np.isclose(delta,mix.sum()+within.sum()):
        raise ValueError("Decomposition failed its sum identity")
    return {"change":float(delta),"age_mix":float(mix.sum()),"within_age":float(within.sum()),
            "mix_by_stratum":mix.tolist(),"within_by_stratum":within.tolist()}


def decompose(exposure0,divisions0,exposure1,divisions1):
    e0,d0,e1,d1 = (np.asarray(x,dtype=float) for x in (exposure0,divisions0,exposure1,divisions1))
    if (len({x.shape for x in (e0,d0,e1,d1)})!=1 or e0.sum()<=0 or e1.sum()<=0 or
            np.any(d0>e0) or np.any(d1>e1) or np.any(np.array([e0,d0,e1,d1])<0)):
        raise ValueError("Invalid group exposure or event totals")
    decomposition=components(e0,d0,e1,d1)
    both=(e0>0)&(e1>0)
    decomposition.update(no_earlier_exposure=np.flatnonzero((e0==0)&(e1>0)).tolist(),
                         no_later_exposure=np.flatnonzero((e1==0)&(e0>0)).tolist(),
                         common_support=components(e0[both],d0[both],e1[both],d1[both]) if both.any() else None)
    return decomposition


def pool(recordings):
    pooled=[]
    for rows in zip(*recordings):
        exposure = np.sum([r["exposure_steps"] for r in rows],axis=0).tolist()
        divisions = np.sum([r["divisions_by_age"] for r in rows],axis=0).tolist()
        totals = [sum(r[key] for r in rows) for key in ("start_count","end_count","endings","arrivals")]
        pooled.append(stats(exposure,divisions,*totals))
    return pooled


def contrasts(days):
    out={}
    for a,b in [(0,1),(1,2),(2,3),(0,3)]:
        x,y = days[a],days[b]
        vectors = [r[key] for r in (x,y) for key in ("exposure_steps","divisions_by_age")]
        pair = decompose(*vectors)
        known = [v[1:] for v in vectors]
        pair["known_births_only"] = decompose(*known) if sum(known[0]) and sum(known[2]) else None
        out[f"{a+1}_to_{b+1}"] = pair
    return out


def analyze(raw, results):
    field_days={}
    labels={}
    for field,prefix in read_fields(raw,results,288).items():
        view = extended(raw,field,prefix)
        field_days[field]=daily(view["counts"],records(view)["events"],transitions(view))
        labels[field]=prefix["well"]
    all_days=pool(list(field_days.values()))
    leave_out={field:contrasts(pool([v for k,v in field_days.items() if k!=field])) for field in field_days}
    return {"age_strata":AGE_LABELS,"hours_per_step":INTERVAL_HOURS,
            "start_frame_inclusive_end_frame_exclusive":[[i*96,(i+1)*96] for i in range(4)],
            "well_ids":labels,"fields":field_days,"pooled_days":all_days,"contrasts":contrasts(all_days),
            "leave_one_well_out":leave_out,
            "equal_well_rate_by_day":[float(np.mean([v[j]["rate"] for v in field_days.values()])) for j in range(4)],
            "source_xml_gzip_sha256":{f:digest(raw/f"MCF10A__20__Annotation__{f}.xml.gz") for f in field_days}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","results","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    save(args.output,analyze(args.raw,args.results))
    print(digest(args.output))
