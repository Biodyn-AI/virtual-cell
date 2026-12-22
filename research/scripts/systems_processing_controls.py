"""Study 701. Source-only empirical RNA controls on the 622 coding axis."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scripts import systems_polymerase_controls as nuclear
from scripts.systems_promoters_issue import REPO, digest, guard, resources
from vhcell.systems_cell import CLOCKS

PLAN = "3b333d8e499d0132a17d1dc8b718c3fc38939d19a52b7ab61c0951246c167585"
WIDE = "de918ebd2e62e1aa988898e3495b2366139786e5679efd9ba731bb78cccec17e"
STRICT = "0585108ad562e9bf152de48c354465c629ebb777f6480e5fbb6f686698ce2846"
POST = (20,40,60,120,240,480)
LABELS = ("exon","center","past","shrink","fade","intron","lag","proximal","distal",
          "tree","history","combine","half","late")
MAPS = ("strict","wide")
NAMES = tuple(f"emp_{m}_{k}" for m in MAPS for k in LABELS)
CODE = (*nuclear.CODE,"scripts/systems_processing_controls.py",
        "tests/test_systems_processing_controls.py","docs/repeat_systems_processing_controls_plan.md")


def check_channels(q):
    """Check all channel masks and both contributions to the delete-one variance."""
    counts = q["retained"]
    available = counts>=4
    available[2:] = (counts[2:]>=2)&available[1]
    observed = np.repeat(available[:,:,None],7,axis=2)
    for name in ("log2fc","variance","mad","omissions","control_omissions"):
        expected = np.repeat(observed[...,None],3,axis=-1) if "omissions" in name else observed
        a = q[name]
        if (not np.array_equal(np.isfinite(a),expected) or np.isinf(a).any()
                or np.any(a[:,:,0][available]!=0)):
            raise ValueError("Invalid channel coverage or baseline")
    error = 2.*(q["omissions"].var(-1)+q["control_omissions"].var(-1))
    gap = float(np.max(np.abs(error[observed]-q["variance"][observed])))
    if gap>1.e-12 or (q["variance"]<0).any() or (q["mad"]<0).any():
        raise ValueError("Invalid dispersion")
    return gap


def features(pol,mark,q,t):
    """Construct two designs using only observations up to the requested source time."""
    columns = []
    for assay in (pol,mark):
        end = sum(0 < clock <= POST[t-1] for clock in set(assay["minutes"]))
        baseline = (assay["counts"][:,:,:2]*(15.e6/assay["depth"][:2])).mean(-1)
        for ratios,base,length in zip(assay["log2fc"],baseline,assay["length"],strict=True):
            columns.extend([ratios[:,:end],np.log1p(base),np.log1p(length),length>0])
    supported = (pol["length"]>0).any(0)|(mark["length"]>0).any(0)
    for i in (1,2,3):
        curve = q["log2fc"][i,:,1:t+1]
        ok = np.isfinite(curve[:,0])
        supported |= ok
        columns.extend([curve,np.sqrt(q["variance"][i,:,1:t+1]),np.log1p(q["retained"][i]),ok])
    direct = np.nan_to_num(np.column_stack(columns))
    # Prior exons are present on every training row. Missing held exons fall back to direct.
    history = np.column_stack([direct,np.nan_to_num(q["log2fc"][0,:,1:t]),
                               np.sqrt(np.nan_to_num(q["variance"][0,:,1:t]))])
    return direct,history,supported


def energy(residual,variance):
    return max(0.,float(np.mean(residual**2-variance)))


def correct(base,y,variance,signal):
    prediction = base.copy()
    ok = np.isfinite(y)&(variance+signal>0)
    prediction[ok] += signal/(signal+variance[ok])*(y[ok]-base[ok])
    return prediction


def fit(x,y,train,hold,support,trees,seed):
    """Predict and independently trace paths on up to eight held examples."""
    if (train&hold).any() or not train.any() or not np.isfinite(y[train]).all():
        raise ValueError("Invalid training fold")
    forest = ExtraTreesRegressor(n_estimators=trees,max_features=.5,min_samples_leaf=12,
                                 n_jobs=1,bootstrap=False,random_state=seed)
    forest.fit(x[train],y[train])
    use = np.flatnonzero(hold&support)
    prediction = np.zeros(len(y))
    if not len(use):
        return prediction,0.
    prediction[use] = forest.predict(x[use])
    sampled = use[np.linspace(0,len(use)-1,min(len(use),8),dtype=int)]
    values = np.zeros(len(sampled))
    for tree in forest.estimators_:
        nodes = tree.tree_
        for i,row in enumerate(x[sampled].astype(np.float32)):
            k = 0
            while nodes.children_left[k]!=-1:
                k = (nodes.children_left if float(row[nodes.feature[k]])<=nodes.threshold[k]
                     else nodes.children_right)[k]
            values[i] += nodes.value[k,0,0]
    gap = float(np.max(np.abs(prediction[sampled]-values/trees)))
    if gap>1.e-12:
        raise ArithmeticError("Tree replay mismatch")
    return prediction,gap


def learn(pol,mark,q,groups,t,map_index,*,trees=48):
    x,h,support = features(pol,mark,q,t)
    raw = q["log2fc"][0,:,t]
    known = np.isfinite(raw)
    noise = q["variance"][0,:,t]+q["mad"][0,:,t]**2/np.maximum(q["retained"][0],1)
    output = {key:np.zeros(len(groups)) for key in ("tree","history","shrink","combine")}
    checks = []
    for fold in range(4):
        resources()
        held = groups==fold
        training = known&~held
        seed = 70100+1000*map_index+100*t+10*fold
        y = raw-np.median(raw[training])
        tree,gap = fit(x,y,training,held,support,trees,seed)
        history = tree.copy()
        usable = support|(known&(t>1))
        if t>1:
            additional,error = fit(h,y,training,held&known,usable,trees,seed+1)
            history[known] = additional[known]
            gap = max(gap,error)
        # Refit for calibration. Neither the held group nor the calibration group informs the fit.
        calibration = training&(groups==(fold+1)%4)
        other = training&~calibration
        inner_y = raw-np.median(raw[other])
        pilot,error = fit(h,inner_y,other,calibration,usable,trees,seed+2)
        direct = energy(y[training],noise[training])
        residual = energy((inner_y-pilot)[calibration],noise[calibration])
        shrink = correct(np.zeros_like(raw),y,noise,direct)
        combine = correct(history,y,noise,residual)
        for key,values in zip(output,(tree,history,shrink,combine),strict=True):
            output[key][held] = values[held]
        checks.append(dict(held=fold,train=int(training.sum()),calibrate=int(calibration.sum()),
                           center=float(np.median(raw[training])),direct=direct,
                           residual=residual,path_gap=max(gap,error)))
    return output,checks


def traces(curves,learned):
    raw = curves[:,:,1:]
    centered = raw-np.nanmedian(raw,axis=1,keepdims=True)
    fade = np.exp2(-np.maximum(0,np.asarray(CLOCKS)-480)[:,None]/240.)
    trace = nuclear.trace
    shrink = trace(learned["shrink"],POST)
    combined = trace(learned["combine"],POST)
    return dict(exon=trace(raw[0],POST),center=trace(centered[0],POST),
                past=trace(centered[0],POST,step=True),shrink=shrink,fade=shrink*fade,
                intron=trace(raw[1],POST),lag=trace(centered[1],POST,lag=20),
                proximal=trace(centered[2],POST),distal=trace(centered[3],POST),
                tree=trace(learned["tree"],POST),history=trace(learned["history"],POST),
                combine=combined,half=combined*.5,late=combined*fade)


def issue(base,output):
    atlas = base/"2026-12-18-systems-atlas/issued/metadata.npz"
    source = base/"2026-12-18-systems-polymerase/issued"
    nascent = base/"2026-12-18-systems-nascent/issued"
    review = base/"2026-12-18-systems-nascent-review"
    out = output/"forecasts.npz"
    stamp = output/"issued.json"
    files = [source/(label+".npz") for label in nuclear.SOURCE_LAYOUT]
    packets = [review/"strict.npz",nascent/"nascent.npz"]
    locks = [source/"issued.json",nascent/"issued.json",review/"strict.json"]
    sys.addaudithook(guard([atlas,*files,*packets,*locks,out,stamp,*(REPO/p for p in CODE)]))
    code = {key:digest(REPO/key) for key in CODE}
    if (code[CODE[-1]]!=PLAN or digest(atlas)!=nuclear.AXIS
            or list(map(digest,locks))!=[nuclear.SOURCE,WIDE,STRICT]):
        raise ValueError("Unregistered code or source")
    chromatin,wide,strict = [json.loads(p.read_bytes()) for p in locks]
    if (chromatin["study"]!=681 or strict["study"]!=693 or wide["study"]!=693
            or chromatin["pins"]["metadata.npz"]!=wide["axis"] or wide["axis"]!=nuclear.AXIS
            or strict["source"]!=WIDE):
        raise ValueError("Incompatible references")
    pins = {}
    for packet,report in zip(files+packets,[chromatin,chromatin,strict,wide],strict=True):
        pins[packet.name] = digest(packet)
        if pins[packet.name]!=report["files"][packet.name]:
            raise ValueError("Modified measurement")
    with np.load(atlas) as f:
        genes,chromosomes = f["genes"],f["chromosome"]
    if genes.shape!=chromosomes.shape or len(set(genes))!=19301 or genes.shape!=(19301,):
        raise ValueError("Invalid coding roster")
    groups = nuclear.folds(chromosomes)
    banks,errors = [],{}
    for label,path in zip(nuclear.SOURCE_LAYOUT,files,strict=True):
        with np.load(path) as f:
            q = dict(f)
        errors[label] = nuclear.verify(q,genes,label)
        banks.append(q)
    rna = np.empty((len(NAMES),len(CLOCKS),len(genes)))
    diagnostics = {}
    for k,(label,path,release) in enumerate(zip(MAPS,packets,[strict,wide],strict=True)):
        resources()
        with np.load(path) as f:
            for key,expected in dict(genes=genes,chromosome=chromosomes,minutes=[0,*POST],
                                     channels=["exon","intron","proximal","distal"],
                                     samples=np.array([f"GSM{i}" for i in range(601318,601339)]).reshape(7,3)).items():
                np.testing.assert_array_equal(f[key],expected)
            q = {s:f[s] for s in ("retained","variance","mad","log2fc","omissions","control_omissions")}
        errors[label] = check_channels(q)
        counts = np.isfinite(q["log2fc"][:,:,0]).sum(1)
        np.testing.assert_array_equal(counts,release["coverage"]["genes"])
        fits,checks = [],[]
        for t,minute in enumerate(POST,1):
            values,folds = learn(*banks,q,groups,t,k)
            fits.append(values)
            checks.append(folds)
            print(label,minute,"calibrated folds",len(folds),flush=True)
        predictions = traces(q["log2fc"],{key:np.column_stack([fit[key] for fit in fits]) for key in fits[0]})
        if tuple(predictions)!=LABELS:
            raise ValueError("Changed forecast list")
        rna[k*len(LABELS):(k+1)*len(LABELS)] = np.stack(list(predictions.values()))
        diagnostics[label] = dict(genes=counts.tolist(),fits=checks)
    if (not np.isfinite(rna).all() or rna[:,0].any() or len(set(NAMES))!=28
            or any(digest(REPO/file)!=pin for file,pin in code.items())):
        raise ValueError("Unstable forecast or code")
    arrays = dict(genes=genes,minutes=np.asarray(CLOCKS),names=np.asarray(NAMES),rna=rna)
    output.mkdir()
    with out.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    with np.load(out) as f:
        for name,value in arrays.items():
            np.testing.assert_array_equal(f[name],value)
    receipt = dict(study=701,plan=PLAN,source=nuclear.SOURCE,axis=nuclear.AXIS,wide=WIDE,strict=STRICT,
                   code=code,inputs=pins,methods=NAMES,minutes=CLOCKS,shape=rna.shape,input_errors=errors,
                   checks=diagnostics,files={out.name:digest(out)})
    with stamp.open("x") as stream:
        print(json.dumps(receipt,indent=2,allow_nan=False),file=stream)
    print("Issued",digest(stamp),flush=True)


if __name__=="__main__":
    issue(*map(Path,sys.argv[1:]))
