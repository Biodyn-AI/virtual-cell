"""Follow witnessed newborn daughters to a confirmed split, unresolved ending or intact landmark."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from lfct_spatial_day4_score import extended
from lfct_spatial_model import digest, read_fields
from lineage_clock import save


STATES = ("division", "unresolved_loss", "visible_undivided")


def daughters(view):
    """Follow one-to-one steps without crossing gaps or merging cells from adjacent tracks."""
    frame = {cell:t for t,cell,*_ in view["spots"]}
    if len(frame)!=len(view["spots"]) or len(frame)!=sum(view["counts"]):
        raise ValueError("Inconsistent spot census or repeated identifiers")
    last = len(view["counts"])-1
    outgoing, parent_count = defaultdict(list), Counter()
    for a,b in view["edges"]:
        if frame[b]==frame[a]+1:
            outgoing[a].append(b)
            parent_count[b]+=1
    supported = {a:kids for a,kids in outgoing.items()
                 if len(kids) in (1,2) and all(parent_count[k]==1 for k in kids)}
    traces=[]
    for mother,kids in supported.items():
        if len(kids)!=2:
            continue
        for first in kids:
            cell=first
            while frame[cell]<last:
                links=supported.get(cell,())
                if len(links)!=1:
                    # The event clock is the *next* observed frame, including the
                    # first absent/ambiguous frame when the daughter is lost.
                    event="division" if len(links)==2 else "unresolved_loss"
                    end=frame[cell]+1
                    break
                cell=links[0]
            else:
                event="last_frame"
                end=last
            traces.append({"birth":frame[first],"mother":mother,"first_spot":first,"event":event,"last_or_event":end})
    return traces


def status(row, age):
    frame=row["birth"]+age
    end=row["last_or_event"]
    if row["event"]=="last_frame":
        return "visible_undivided" if frame<=end else "short_followup"
    return row["event"] if end<=frame else "visible_undivided"


def summarize(groups, age, earlier=None):
    by_well={}
    for well,rows in groups.items():
        selected=rows if earlier is None else [r for r in rows if status(r,earlier)=="visible_undivided"]
        counts=Counter(status(r,age) for r in selected)
        if "short_followup" in counts:
            raise ValueError("A birth does not have the matched observation window")
        by_well[well]={"daughters":len(selected),"counts":{s:counts[s] for s in STATES}}
    n=sum(v["daughters"] for v in by_well.values())
    totals={s:sum(v["counts"][s] for v in by_well.values()) for s in STATES}
    populated=[r for r in by_well.values() if r["daughters"]]
    fractions={s:totals[s]/n if n else None for s in STATES}
    equal={s:float(np.mean([r["counts"][s]/r["daughters"] for r in populated])) if populated else None for s in STATES}
    omitted={}
    for s in STATES:
        remaining=[(totals[s]-r["counts"][s])/(n-r["daughters"]) for r in by_well.values() if n>r["daughters"]]
        omitted[s]=[min(remaining),max(remaining)] if remaining else None
    return {"daughters":n,"eligible_wells":len(populated),"counts":totals,"fractions":fractions,
            "equal_well_fractions":equal,"leave_one_well_out_range":omitted,"by_well":by_well}


def cohort(fields, lo, hi, ages):
    groups={k:[r for r in rows if lo<=r["birth"]<hi] for k,rows in fields.items()}
    return {"birth_hours":[lo/4,hi/4],"daughters":sum(map(len,groups.values())),
            "eligible_wells":sum(bool(rows) for rows in groups.values()),
            "landmarks":{str(age//4):summarize(groups,age) for age in ages},
            "subsequent":{f"{a//4}_to_{b//4}":summarize(groups,b,a) for i,a in enumerate(ages) for b in ages[i+1:]}}


def paired_changes(first, later):
    contrasts={}
    for age, x in first["landmarks"].items():
        y=later["landmarks"][age]
        shared=[k for k in x["by_well"] if x["by_well"][k]["daughters"] and y["by_well"][k]["daughters"]]
        by_well={k:{s:y["by_well"][k]["counts"][s]/y["by_well"][k]["daughters"]
                    -x["by_well"][k]["counts"][s]/x["by_well"][k]["daughters"] for s in STATES} for k in shared}
        contrasts[age]={"shared_wells":len(shared),"equal_well_change":{
            s:float(np.mean([r[s] for r in by_well.values()])) if shared else None for s in STATES},
            "by_well_change":by_well}
    return contrasts


def analyze(raw,results):
    fields, sources, witnessed={}, {}, {}
    for key,prefix in read_fields(raw,results,288).items():
        view=extended(raw,key,prefix)
        if len(view["counts"])!=385:
            raise ValueError("The fourth day is required for identically followed cohorts")
        well=prefix["well"]
        fields[well]=daughters(view)
        sources[well]=digest(raw/f"MCF10A__20__Annotation__{key}.xml.gz")
        witnessed[well]=len(fields[well])//2
    summary={}
    for name,width,ages in (("broad",96,[48,72,96]),("extended",48,[48,72,96,144])):
        cohorts=[cohort(fields,b,b+width,ages) for b in (0,96,192)]
        summary[name]={"cohorts":cohorts,"adjacent_birth_cohort_changes":[paired_changes(a,b) for a,b in zip(cohorts,cohorts[1:])]}
    return {"hours_per_frame":.25,"all_confirmed_splits_by_well":witnessed,"compressed_XML_sha256_by_well":sources,**summary}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","results","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    save(args.output,analyze(args.raw,args.results))
    print(digest(args.output))
