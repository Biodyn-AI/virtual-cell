"""Score frozen human-cell re-entry forecasts against four independent published cohorts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from reentry_rpe_transfer import NATIVE_LOCK, donor_curves, score_panel

SOURCES = {
    "spalluto-001.jpg":"7728fec33ade95c96e6236227410ac0cb416f937d022259edafbc10d9f771a54",
    "rpe_facs-000.jpg":"4b4227c828f730b93ef8937cecdc1dcb0eae20094644e4b24740177985d35246",
    "chen-original":"09e93239c0e7d8a16b6149bdba54363a475adf920880f2cb4f3b4b92e6a5f1c5",
    "PMC6788831.pdf":"d43488ac9ab6c30a6832ec7a20725d17f5f0d4f8d5f464251774d4fcabcafc47",
    "PMC6788831-pages.txt":"17e55bb2f0dd0ea8ce8fd9850f3990ce39a4f746a1c5c932577a65f7fc1a62c3",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def spalluto(path):
    img = np.asarray(Image.open(path).convert("L"))
    # Five black bars and eight equally spaced labelled ticks on the original embedded JPEG.
    mids = [103,146,188,230,272]
    tops = [float(np.median([44 + np.flatnonzero(img[44:280,x] < 80)[0] for x in range(mid-3,mid+4)])) for mid in mids]
    curve = (280 - np.array(tops))*70/(280-43)
    return {"hours":[12,14,16,18,24],"S":curve.tolist(),
            "coordinates":{"x_centers":mids,"y_tops":tops,"y_0":280,"y_70":43}}


def zhou(path):
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(int)
    mids = [346,437,528,619,709]
    top_rows, bottom_rows = [], []
    for x in mids:
        # Sample the bar interior away from centrally drawn error bars.
        bounds=[]
        for xx in (x-10,x-8,x-7,x+7,x+8,x+10):
            r,g,b = rgb[742:1052,xx].T
            red = np.flatnonzero((r-g>39)&(r-b>28))
            bounds.append((742+red.min()-.5,742+red.max()+.5))
        a,b = np.median(bounds,axis=0)
        top_rows.append(a)
        bottom_rows.append(b)
    top = np.asarray(top_rows)
    per_pixel = 100/(1051-742.5)
    return {"hours":[0,12,16,20,24],"S":((bottom_rows-top)*per_pixel).tolist(),
            "G2M":((top-742.5)*per_pixel).tolist(),
            "coordinates":{"x_centers":mids,"y_red_top":top_rows,"y_red_bottom":bottom_rows,"y_0":1051,"y_100":742.5}}


def chen(path):
    # Point centers are recorded on a 2x view of the specified original TIFF crop.
    # Open circles identify synchronized S, open triangles synchronized G2/M.
    img = Image.open(path)
    if img.size!=(1488,1886):
        raise ValueError("Incorrect Chen source resolution")
    marks = {"S":[530,468,385,204,131,218,336,401,449],"G2M":[583,575,567,558,535,426,317,458,527],
             "unsynchronized_S":[516,448,389,375,340,362,389,419,433],
             "unsynchronized_G2M":[539,532,523,517,478,466,473,511,518]}
    x = np.asarray([123,197,271,344,418,492,565,639,713])
    img = np.asarray(img.convert("L"))
    for series in marks.values():
        # Each recorded center must have a dark marker edge or line on the source.
        for xx,yy in zip(630+(x/2).astype(int),700+(np.asarray(series)/2).astype(int)):
            if img[yy-5:yy+6,xx-5:xx+6].min()>=100:
                raise ValueError("Missing indicated marker")
    return {"hours":list(range(12,29,2)),**{k:((585-np.array(yy))*80/(585-53)).tolist() for k,yy in marks.items()},
            "coordinates":{"source_crop":[630,700,1035,1025],"view_scale":2,
                           "view_x":x.tolist(),"view_y":marks,"view_y_0":585,"view_y_80":53}}


def giotti(path):
    page = path.read_text().split("\f")[2]
    if "48 h starved" not in page or "24 h post-serum" not in page:
        raise ValueError("Giotti panel identity missing")
    obs = {"hours":[0,24]}
    for dest,label in (("S","S"),("G2M","G2/M")):
        values = [float(n) for n in re.findall(r"(?<!\w)"+label+r"\s*:\s*(\d+(?:\.\d+)?)",page)]
        if len(values)!=3:
            raise ValueError(f"Expected asynchronous, 48h starved and 24h refed {label} values")
        obs[dest] = values[1:]
        obs["unsynchronized_"+dest] = values[0]
    return obs


def score(raw, frozen):
    if digest(frozen)!=NATIVE_LOCK or any(digest(raw/k)!=h for k,h in SOURCES.items()):
        raise ValueError("Forecast or registered source bytes differ")
    fit=json.loads(gzip.decompress(frozen.read_bytes()))
    assays={"Spalluto":spalluto(raw/"spalluto-001.jpg"),"Zhou":zhou(raw/"rpe_facs-000.jpg"),
            "Chen":chen(raw/"chen-original"),"Giotti":giotti(raw/"PMC6788831-pages.txt")}
    summaries={}
    for study, assay in assays.items():
        hours=np.asarray(assay["hours"])
        for site in ("S","G2M"):
            if site not in assay:
                continue
            key="S_pulse_30m" if study=="Spalluto" else site
            methods={m:np.interp(hours,fit["hours"],v[key]) for m,v in fit["phase"].items()}
            # Primary retinal comparison uses the other RPE1 study. The fibroblast
            # cohorts and cross-cell-type transfers are explicitly labelled.
            donors={"Spalluto":["Zhou","Chen"],"Zhou":["Spalluto","Chen"],
                    "Chen":["Zhou","Spalluto"],"Giotti":["Chen","Zhou","Spalluto"]}[study]
            for donor in donors:
                source=assays[donor]
                if site not in source:
                    continue
                t=np.asarray(source["hours"]); valid=t>0
                for label,curve in donor_curves(t[valid],np.asarray(source[site])[valid],hours).items():
                    methods[donor+"/"+label]=curve
            block=score_panel(hours,assay[site],methods,20 if study=="Zhou" and site=="S" else None)
            controls={}
            if hours[0]==0:
                controls["receiving_deprived_control"]=np.repeat(assay[site][0],len(hours))
            if "unsynchronized_"+site in assay:
                controls["same_study_asynchronous_control"]=np.broadcast_to(assay["unsynchronized_"+site],len(hours))
            if controls:
                block["receiving_control_comparators"]=score_panel(hours,assay[site],controls)["no_receiving_values"]
            summaries[study+"/"+site]=block
    return {"forecast_sha256":NATIVE_LOCK,"source_sha256":SOURCES,"measurements":assays,"comparisons":summaries}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","frozen","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    packed=json.dumps(score(args.raw,args.frozen),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    args.output.write_bytes(gzip.compress(packed,mtime=0))
