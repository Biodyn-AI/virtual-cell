"""Transfer sparse live-count trajectories to UMass continuous etoposide exposure."""
import numpy as np
from openpyxl import load_workbook

from death_benchmark_counts import DIRECT, aliases, checked, match_name


def sparse_score(raw, panels):
    times, curves, _ = panels["U2OS"]
    etoposide=match_name("Etoposide",aliases(curves))
    if not etoposide:
        raise ValueError("Missing exact Stanford etoposide reference")
    book=load_workbook(checked(raw,DIRECT["extended5a"]),read_only=True,data_only=True)
    try:
        rows=list(book["ExData 5a"].values)
    finally:
        book.close()
    doses=[0,1,10,100,200,5000]
    if [rows[3][i] for i in range(2,14,2)]!=[f"{d} nM" for d in doses]:
        raise ValueError("Unexpected assay dose header")
    points={int(r[1]*24):np.array(r[2:14],float).reshape(-1,2) for r in rows if isinstance(r[1],(int,float))}
    outputs={}
    for previous,origin,end in ((0,24,72),(24,72,144)):
        horizon=end-origin
        # Only donor counts are used to construct references before receiving future values enter scoring.
        donors={}
        for name,curve in curves.items():
            if not np.all(np.isfinite(curve)) or np.any(curve<0):
                continue
            source=np.interp([previous,origin,origin+24],times,curve)
            if origin+24>times[-1]:
                raise ValueError("Source has inadequate follow-up")
            logs=np.log2(source+1)
            donors[name]=((logs[1]-logs[0])/(origin-previous), (logs[2]-logs[1])/24)
        ep,ef=donors[etoposide]
        rates=np.array([v for n,v in donors.items() if n!=etoposide])
        output=[]
        observed=points[end]
        for j,d in enumerate(doses):
            other=[k for k in range(len(doses)) if k!=j]
            for rep in range(2):
                start=points[origin][j,rep]
                earlier=points[previous][j,rep]
                if start<=0 or earlier<=0:
                    raise ValueError("Nonpositive sparse count prefix")
                rate=np.log2(start/earlier)/(origin-previous)
                closest=np.argsort(abs(rates[:,0]-rate),kind="stable")[:48]
                slope={"constant":0.,"recent_rate":rate,"source_exact_rate":ef,
                       "source_deceleration":rate+ef-ep,
                       "half_source_deceleration":rate+.5*(ef-ep),
                       "matched_other_compounds":float(np.median(rates[closest,1]))}
                estimates={k:max(0.,start*2**np.clip(v*horizon,-8,8)) for k,v in slope.items()}
                if end <= times[-1]:
                    at_origin, at_end = np.interp([origin,end],times,curves[etoposide])
                    estimates["complete_stanford_5um"] = start*(at_end+1)/(at_origin+1)
                # Privileged live-only observations from other dose/equal-dose physical replicates.
                observed_log_change=np.log2((points[end]+.01)/(points[origin]+.01))
                nearest=np.interp(np.log1p(d),np.log1p(np.array(doses)[other]),observed_log_change[other].mean(axis=1))
                estimates["other_doses"]=max(0.,(start+.01)*2**nearest-.01)
                peer=observed_log_change[j,1-rep]
                estimates["same_dose_other_replicate"]=max(0.,(start+.01)*2**peer-.01)
                output.append(dict(dose_nm=d,replicate=rep+1,start=start,observed=observed[j,rep],estimates=estimates))
        metrics={}
        for group,subset in (("all",output),("treated",[r for r in output if r["dose_nm"]>0]),("five_um",[r for r in output if r["dose_nm"]==5000]),
                             ("sharp",[r for r in output if r["observed"]<=.7*r["start"]])):
            metrics[group]={"n":len(subset),"mae":{m:float(np.mean([
                abs(np.log2((r["estimates"][m]+.01)/(r["observed"]+.01))) for r in subset]))
                for m in output[0]["estimates"]} if subset else {}}
        outputs[str(origin)]=dict(metrics=metrics,records=output,matched_donor=etoposide)
    return outputs
