"""Test the Lo continuous-arrest rule against count curves from Rakshit et al."""
import argparse
from pathlib import Path

import numpy as np

from fate_transfer_cdk2 import digest, labels
from fate_transfer_counts import integrated, read_panel
from hms_vehicle_growth import euler_lotka
from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


SOURCES = {1:"59a6f0c7f766bc2e541e1940ad5e8691e1cfafc9aa8b907570075b9a74b56e17",
           6:"e7b6857f372a0944903be50245dde5aaafdfb659014e38cd7f3492f9e4025b72"}
# x-origin, pixels per hour, y-origin at zero, pixels per normalized count
PANELS = {"reporters_pooled":(1,1879,30.30,1413.5,520.5),
          "scramble":(6,309.5,21.10,771.5,91.76), "MTF1_KD":(6,1790.8,19.95,760.5,91.38)}
COLORS = {"MM":(2,2,2),"ZD2":(62,175,217),"ZD3":(9,61,119)}


def pigment(strip, rgb, early):
    distances = np.linalg.norm(strip.astype(float)-rgb,axis=2)
    y,x = np.where(distances < 37)
    if len(set(x)) >= max(3, strip.shape[1]//4):
        return np.array([min(y),np.median(y),max(y)]), "visible_mean_ink"
    if early:
        y,_ = np.where(strip.min(2) < 200)
        if len(y):
            return np.array([min(y),(min(y)+max(y))/2,max(y)]), "all_ink_anchor_bound"
    return None


def digitize(raw, hours):
    from PIL import Image

    images = {}
    for fig,sha in SOURCES.items():
        path = raw/f"publisher_fig{fig}_lrg.jpg"
        if digest(path) != sha:
            raise ValueError("Unexpected Rakshit figure")
        images[fig] = Image.open(path)
    observations = {}
    for group,(fig,x0,sx,y0,sy) in PANELS.items():
        conditions = ("MM","ZD2") if fig==1 else COLORS.keys()
        final = 35 if fig==1 else 48
        for h in hours:
            if h > final or (h==35 and fig==6):
                continue
            # An axis line occupies the last few columns. Use adjacent data
            # pixels approaching the illustrated time from inside the panel.
            width = .8 if fig==1 else .24
            left = x0 + sx*(h-width)
            right = x0 + sx*(h if h==12 or h==final else h+width/2)
            if h==final:
                right -= 6
                left -= 4
            ylow,yhigh = ((.82,1.55) if h==12 else (.82,2.38)) if fig==1 else (
                          (.50,2.05) if h==12 else (.25,7.83))
            top = round(y0-sy*yhigh)
            strip = np.asarray(images[fig].crop((round(left),top,round(right)+1,round(y0-sy*ylow))))
            for condition in conditions:
                ink = pigment(strip,COLORS[condition],h==12)
                if ink is None:
                    observations[f"{group}/{condition}/{h}"] = None
                    continue
                pixels,method = ink
                counts = (y0-top-pixels[::-1])/sy
                width_bias = .015 if fig==1 else .07
                counts += np.array([-width_bias,0,width_bias])
                if fig==1:
                    method += "_sensor_unresolved"
                observations[f"{group}/{condition}/{h}"] = {"range":counts.tolist(),"extraction":method}
    return observations


def direct(anchor, horizon, control, rate):
    elapsed = horizon-12
    exponential = anchor**(horizon/12)
    return {"condition_arrest":exponential if control else anchor, "persistence":anchor,
            "own_exponential":exponential,"own_linear":np.maximum(.01,1+(anchor-1)*horizon/12),
            "London_cycle":anchor*np.exp(rate*elapsed)}


def error_range(guess,obs):
    p0,_,p1 = guess
    y0,_,y1 = obs
    low = max(0.,np.log2(y0/p1),np.log2(p0/y1))
    high = max(abs(np.log2(p0/y1)),abs(np.log2(p1/y0)))
    return [float(low),float(high)]


def lo_folds(result_dir, svg):
    read = lambda name: load(result_dir/f"fate_transfer_{name}.json.gz")
    histories,calibration = read("prefix"),read("clock")
    rate = euler_lotka(araujo_cycles())
    targets = [24,35,48]
    published = read_panel(svg,[12,*targets])
    ctrl = np.array(read("count_prefix")["MM"])
    control_rate = np.mean(np.log(ctrl[:,1]/ctrl[:,0]))/12
    control_states,_ = labels(np.array(histories["MM"],dtype=float),4)
    ctrl_prefix = control_states[:,8:20]
    ctrl_high = np.mean((ctrl_prefix==2).sum(0)/(ctrl_prefix>=0).sum(0))
    factors = {}
    for medium, traces in histories.items():
        state,age = labels(np.array(traces,dtype=float),4)
        origins = np.bincount(state[:,-1]*4+age[:,-1],minlength=12)/len(state)
        law = np.asarray(calibration["laws"][medium])
        wells = np.array(published[medium])
        for i,h in enumerate(targets):
            factors[f"{medium}/{h}"] = {
                "Lo_London_active":float(np.exp(rate*integrated(origins,law,[0,1,1],h-12))),
                "Lo_control_high":float(np.exp(control_rate*integrated(origins,law,[0,0,1],h-12)/ctrl_high)),
                "Lo_measured":float(np.exp(np.mean(np.log(wells[:,i+1]/wells[:,0]))))}
    return factors


def freeze(early_path, previous, lo_svg):
    early = load(early_path)
    rate = euler_lotka(araujo_cycles())
    folds = lo_folds(previous,lo_svg)
    forecasts = {}
    for key, row in early.items():
        if row is None:
            continue
        group,medium,_ = key.split("/")
        anchor=np.array(row["range"])
        for hour in (24,35 if group=="reporters_pooled" else 48):
            control = medium=="MM"
            models=direct(anchor,hour,control,rate)
            donor=folds[f"{'MM' if control else 'ZD'}/{hour}"]
            models.update({k:anchor*f for k,f in donor.items()})
            forecasts[f"{group}/{medium}/{hour}"] = {k:v.tolist() for k,v in models.items()}
    return {"early_sha256":digest(early_path),"implementation_sha256":digest(Path(__file__)),
            "previous_sha256":{p.name:digest(p) for p in [lo_svg,*[previous/f"fate_transfer_{name}.json.gz"
                            for name in ("prefix","clock","count_prefix")]]},"forecasts":forecasts}


def score(raw, early_path, frozen_path, checksum):
    if digest(frozen_path)!=checksum:
        raise ValueError("Unexpected frozen model")
    early,frozen=load(early_path),load(frozen_path)
    if digest(early_path)!=frozen["early_sha256"]:
        raise ValueError("Unexpected early counts")
    observed=digitize(raw,[24,35,48])
    scores={}
    for key,rec in observed.items():
        if rec is None or key not in frozen["forecasts"]:
            scores[key]={"measured":False}
            continue
        group,medium,h=key.split("/")
        guess=dict(frozen["forecasts"][key])
        opposite={"scramble":"MTF1_KD","MTF1_KD":"scramble"}.get(group)
        other=observed.get(f"{opposite}/{medium}/{h}")
        if other:
            other_early=np.array(early[f"{opposite}/{medium}/12"]["range"])
            own=np.array(early[f"{group}/{medium}/12"]["range"])
            guess["observed_other_genotype"]=list(own*np.array(other["range"])/other_early[::-1])
        truth=rec["range"]
        out={}
        for name,v in guess.items():
            signed=float(np.log2(v[1]/truth[1]))
            out[name]={"predicted":v,"signed_log2":signed,"mae":abs(signed),"range":error_range(v,truth)}
        scores[key]={"measured":True,"observed":rec,"methods":out}
    return {"frozen_sha256":checksum,"sources_sha256":SOURCES,"outcomes":scores}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prefix","freeze","score"))
    p.add_argument("output",type=Path)
    for name in ("raw","early","previous","lo_svg","frozen"):
        p.add_argument("--"+name.replace("_","-"),type=Path)
    p.add_argument("--checksum")
    args=p.parse_args()
    if args.phase=="prefix":
        payload=digitize(args.raw,[12])
    elif args.phase=="freeze":
        payload=freeze(args.early,args.previous,args.lo_svg)
    else:
        payload=score(args.raw,args.early,args.frozen,args.checksum)
    save(args.output,payload)
    print(digest(args.output))
