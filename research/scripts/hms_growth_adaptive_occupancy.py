"""Hold out both fields of one Min well when fitting how donor growth varies with count."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hms_growth_adaptive import at,prefix
from hms_growth_adaptive_selection import select_curve
from hms_vehicle_growth_data import digest
from lineage_clock import load,save


def density_fit(records,held):
    x,y,weights=[],[],[]
    for well,pairs in records.items():
        if well==held:
            continue
        for anchor,target in pairs:
            x.append(np.log2(anchor+.5));y.append(np.log2((target+.5)/(anchor+.5)))
            weights.append(1/len(pairs))
    x,y,w=np.array(x),np.array(y),np.array(weights)
    w=w/w.sum()
    mx,my=w@x,w@y
    slope=(w@((x-mx)*(y-my)))/(w@((x-mx)**2)+.25**2)
    return float(mx),float(my),float(slope)


def audit(panel):
    outputs={}
    for lab,windows in (("Min",((12,24),(21,45),(24,36),(24,48),(27,51),(36,48))),
                        ("Clemson",((21,45),(24,48),(48,72)))):
        curves={name:c for name,c in panel["curves"].items() if name.split("|")[0]==lab}
        for origin,target in windows:
            records=defaultdict(list)
            tests=defaultdict(list)
            for name,c in sorted(curves.items()):
                well=name.split("|")[1]
                t,n=prefix(c["hours"],c["counts"],origin)
                truth=at(c,target)
                if truth is None or t[-1]!=origin:
                    raise ValueError("Cannot align well timing")
                records[well].append((n[-1],truth))
                tests[well].append((name,n[-1],truth,select_curve(t,n,[target])[0][0]))
            rows={}
            for held,fields in tests.items():
                mx,my,slope=density_fit(records,held)
                donor=np.mean([np.log2(sum(b+.5 for a,b in pairs)/sum(a+.5 for a,b in pairs))
                               for well,pairs in records.items() if well!=held])
                predictions=[]
                for index,(name,anchor,truth,hist) in enumerate(fields):
                    local=mx-np.log2(anchor+.5)
                    density=max(0.,(anchor+.5)*2**(my-slope*local)-.5)
                    same=np.mean([np.log2((v[index][1]+.5)/(v[index][0]+.5)) for w,v in records.items() if w!=held])
                    p={"density":density,"constant_slope":(anchor+.5)*2**my-.5,
                       "pooled_donor":(anchor+.5)*2**donor-.5,"site_donor":(anchor+.5)*2**same-.5,
                       "history":hist,"blend":np.sqrt((hist+.5)*(density+.5))-.5}
                    predictions.append({"site":name,"anchor":float(anchor),"truth":truth,"pred":p})
                truth=np.mean([r["truth"] for r in predictions])
                errors={m:float(np.log2((np.mean([r["pred"][m] for r in predictions])+.5)/(truth+.5))) for m in p}
                rows[held]={"slope":slope,"sites":predictions,"signed_log2":errors}
            outputs[f"{lab}|{origin}|{target}"]={"wells":rows,"mae":{m:float(np.mean([abs(v["signed_log2"][m]) for v in rows.values()])) for m in errors}}
    return outputs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
    save(args.output,{"results":audit(load(args.panel)),"input_sha256":digest(args.panel)})
