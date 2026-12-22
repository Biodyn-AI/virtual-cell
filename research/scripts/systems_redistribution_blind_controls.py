"""Study 817. Six historical experiments, one current control pair, no target response."""
from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts import systems_polysomes_context as old
from scripts import systems_redistribution_components as historical
from scripts import systems_serum_roster as atlas
from scripts import systems_serum_split as split
from scripts.systems_promoters_score import normal_pressure
from scripts.systems_serum_reader import BASE, REPO, receipt, require, safe


ROOT = BASE/"2026-12-18-systems-redistribution-blind-controls"
INPUTS = ROOT.with_name("2026-12-18-systems-redistribution-blind-inputs")
PLAN = "6cd78da37ba375b1090749b6815c7efe2684677108ccb38fb7a911510916f805"
GATE = "522c2b31779183cef21412ef5899cf027efd60fa0e692909189d58ceb4e98cf3"
FIELD = "2451d932be65ac6b95024e805728b0ce5663290432ced8e0a22a815972c46b11"
CODE = ("docs/repeat_systems_redistribution_blind_controls_plan.md",
        "scripts/systems_redistribution_blind_controls.py","tests/test_systems_redistribution_blind_controls.py",
        "scripts/systems_redistribution_components.py","scripts/systems_polysomes_context.py",
        "scripts/systems_serum_reader.py","scripts/systems_serum_roster.py","scripts/systems_serum_split.py",
        "scripts/systems_promoters_score.py","src/vhcell/systems_polysomes_context.py",
        "results/systems_polysomes_context_lock.json")
SITES = {"drug":{"NYU":2,"MontrealC":3,"MontrealD":3},"state":{"Brown":3,"Leuven":3}}
DOMAIN = {"drug":"drug","state":"serum"}
SOURCES = ("serum_Trento","serum_Karolinska","oxygen_Barcelona","oxygen_Karolinska",
           "drug_Colorado","drug_Karolinska")
FAMILIES = ("observed","profile_average","four_adjustment")
SUMMARIES = ("all_mean","all_median","domain_mean","domain_median")
LEARNERS = ["pooled_ridge","pooled_boost","domain_ridge","domain_boost"]
EXTERNAL = receipt(REPO/CODE[-1],FIELD)["methods"][:115]
METHODS = EXTERNAL+[f"{family}.{k}" for family in FAMILIES for k in (*SOURCES,*SUMMARIES)]+LEARNERS
SETTINGS = {"primary":.1,"sensitivity":1.}
MIN_GENES = 10000


@dataclass(frozen=True)
class Reference:
    chromosome: np.ndarray
    annotations: np.ndarray
    external: np.ndarray


@dataclass(frozen=True)
class Source:
    axis: np.ndarray
    groups: np.ndarray
    controls: np.ndarray
    observed: np.ndarray
    profile_average: np.ndarray
    four_adjustment: np.ndarray


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def stamp():
    return {name:sha(safe(REPO,name)) for name in CODE}


def checked(root,name,pin):
    path = safe(root,name)
    require(sha(path)==pin,"Modified packet")
    return path


def reference():
    """Recreate the original 115 priors without loading historical experiment masks."""
    genes = atlas.reference()
    def source(folder):
        pin,key = old.INPUTS[folder]
        root = BASE/("2026-12-18-systems-"+folder)/"issued"
        note = receipt(safe(root,"issued.json"),pin)
        return np.load(checked(root,key,note["files"][key]),allow_pickle=False)
    with (source("polysomes") as base,source("polysomes-roster") as roster,
          source("estradiol") as e2,source("architecture") as arch):
        for table in (base,roster,e2,arch):
            np.testing.assert_array_equal(table["genes"],genes.genes)
        np.testing.assert_array_equal(roster["chromosome"],genes.chromosome)
        values = dict(zip(e2["names"],e2["forecast"].T,strict=True))
        direct = old.exogenous(base["names"],base["predictions"],values)
        require(list(direct)==EXTERNAL and np.all(direct["688.zero"]==0.),"External bank mismatch")
        chemistry = np.column_stack([np.log2(1.+values[k]) if k in
            ("span_bp","half_min","hah_vehicle","wang_vehicle") else values[k] for k in old.PRIOR])
        annotations = np.column_stack([roster["bio"],old.architecture(arch["features"],arch["valid"]),chemistry])
    external = np.stack(list(direct.values()))
    require(np.isfinite(annotations).all() and np.isfinite(external).all(),"Missing reference")
    return Reference(np.asarray(genes.chromosome),annotations,external)


def validate_axis(axis,chrom,groups,ref):
    require(axis.ndim==1 and axis.dtype==np.int64 and MIN_GENES<=len(axis)<=len(ref.chromosome)
            and 0<=axis[0]<=axis[-1]<len(ref.chromosome) and (np.diff(axis)>0).all()
            and np.array_equal(ref.chromosome[axis],chrom) and len(np.unique(chrom))>=20
            and groups.dtype.kind in "iu" and np.array_equal(groups,split.split_axis(chrom)),"Bad coding axis")


def source_panels(ref,setting):
    """Only registered historical 793/797 assays, forecasts and six matching 805 panels."""
    q = SETTINGS[setting]
    records = {}
    for study,tag in [(793,"profiles"),(797,"forecast"),(805,"gate")]:
        root = BASE/("2026-12-18-systems-redistribution-"+tag)/"predictions"
        pin = GATE if study==805 else historical.ISSUES[study]
        ledger = receipt(safe(root,"issued.json"),pin)
        require(ledger["study"]==study,"Wrong historical ledger")
        records[study] = root,ledger
    require(records[805][1]["sources"]=={"earlier":historical.ISSUES[793],"drug":historical.ISSUES[797]},
            "Mismatched historical adjustments")
    panels = []
    for key in SOURCES:
        normal_pressure()
        tag,site = key.split("_")
        path = "redistribution-acquisition/issued" if tag=="drug" else tag+"-frozen-data"
        folder = BASE/("2026-12-18-systems-"+path)
        note = receipt(safe(folder,"issued.json"),historical.ACQUISITIONS[tag])
        require(note["synthetic"] is False,"Synthetic history")
        name = site+".npz"
        with np.load(checked(folder,name,note["files"][name]),allow_pickle=False) as f:
            axis,raw = f["common"],f["raw"]
        chrom = ref.chromosome[axis]
        groups = split.split_axis(chrom)
        validate_axis(axis,chrom,groups,ref)
        observed = historical.targets(raw,groups,q)
        transfers = []
        prior = (797,site) if tag=="drug" else (793,tag+"/"+site)
        for (study,prefix),label in zip((prior,(805,key)),FAMILIES[1:],strict=True):
            root,ledger = records[study]
            file = prefix+"_"+setting+"/forecasts.npz"
            with np.load(checked(root,file,ledger["files"][file]),allow_pickle=False) as f:
                for k,v in (("common",axis),("groups",groups),("chromosome",chrom),("labels",ledger["methods"])):
                    np.testing.assert_array_equal(f[k],v)
                p = f["predictions"]
                require(p.shape==(len(ledger["methods"]),*observed.shape),"Source axes changed")
                if study!=805:
                    require(ledger["methods"][:115]==EXTERNAL,"Earlier bank changed")
                    for j in range(p.shape[2]):
                        np.testing.assert_array_equal(p[:115,:,j],ref.external[:,axis])
                transfers.append(p[ledger["methods"].index(label)].copy())
                del p
        panels.append(Source(axis,groups,raw[:,0].copy(),observed,*transfers))
    return panels


def control(pair,groups,q):
    """Compute each scale with other chromosome groups using one control pair only."""
    require(pair.shape==(len(groups),2),"Expected one control pair")
    view = np.empty((len(pair),5))
    for k in range(4):
        packet = split.query(pair,groups,(k,),q)
        view[packet["indices"]] = packet["x"][:,:5]
    t,p,delta,_,_ = view.T
    avg = .5*(t+p)
    return np.column_stack((view,avg,np.abs(delta),t*t,p*p,delta*delta,avg*delta))


def align(panels,n):
    """Match gene coordinates before aggregation. Keep unavailable positions as missing."""
    require(len(panels)==len(SOURCES),"Incomplete history")
    prior = np.full((len(FAMILIES),len(SOURCES),n),np.nan)
    for j,panel in enumerate(panels):
        for a,label in enumerate(FAMILIES):
            v = getattr(panel,label)
            require(v.shape==panel.observed.shape and np.isfinite(v).all(),"Incomplete source")
            prior[a,j,panel.axis] = v.mean(axis=1)
    return prior


def transfers(prior,domain,exclude=None):
    """Return all direct transfers and only their aggregate features for regressions."""
    available = np.arange(len(SOURCES))!=exclude
    matched = available & np.array([s.startswith(domain+"_") for s in SOURCES])
    require(matched.any(),"No matched domain")
    summary = []
    support = []
    for mask in (available,matched):
        values = prior[:,mask]
        count = np.isfinite(values[0]).sum(axis=0)
        # Fill only empty columns. A true zero is an observed value, not missing support.
        values[:,:,count==0] = 0.
        summary.extend([np.nanmean(values,axis=1),np.nanmedian(values,axis=1)])
        support.append(count/mask.sum())
    aggregate = np.stack(summary,axis=1)
    direct = np.concatenate((np.nan_to_num(prior),aggregate),axis=1).reshape(30,-1)
    return direct,np.column_stack((aggregate.reshape(12,-1).T,*support))


def training(ref,panels,prior,q):
    features,targets,weights,ids = [],[],[],[]
    for j,panel in enumerate(panels):
        domain = SOURCES[j].split("_")[0]
        _,transfer = transfers(prior,domain,exclude=j)
        # A training label is never an input for this source, even via its own smoother.
        constant = np.column_stack((ref.annotations[panel.axis],transfer[panel.axis]))
        for k,y in enumerate(panel.observed.T):
            x = control(panel.controls[:,:,k],panel.groups,q)
            features.append(np.column_stack((x,constant)).astype(np.float32))
            targets.append(y)
            weights.append(np.full(len(y),1./panel.observed.size))
            ids.append(np.full(len(y),j,dtype=np.int8))
    w = np.concatenate(weights)
    return np.vstack(features),np.concatenate(targets),w/w.mean(),np.concatenate(ids)


def regressions(x,y,w):
    w = w/w.mean()
    scale = StandardScaler().fit(x,sample_weight=w)
    ridge = Ridge(alpha=.03*len(y),solver="cholesky").fit(scale.transform(x),y,sample_weight=w)
    boost = HistGradientBoostingRegressor(loss="absolute_error",max_iter=96,learning_rate=.07,
        max_leaf_nodes=15,min_samples_leaf=160,l2_regularization=1.,max_bins=63,
        random_state=817,early_stopping=False).fit(x,y,sample_weight=w)
    return scale,ridge,boost


@dataclass(frozen=True)
class Trained:
    q: float
    direct: np.ndarray
    constant: np.ndarray
    models: tuple

    def predict(self,axis,groups,pair):
        x = np.column_stack((control(pair,groups,self.q),self.constant[axis])).astype(np.float32)
        estimates = [self.direct[:,axis]]
        for scale,ridge,boost in self.models:
            estimates.extend([ridge.predict(scale.transform(x)),boost.predict(x)])
        out = np.vstack(estimates)
        require(out.shape==(len(METHODS),len(axis)) and np.isfinite(out).all(),"Incomplete prediction")
        return out


def fit(ref,panels,q,domain):
    normal_pressure()
    prior = align(panels,len(ref.chromosome))
    direct,summary = transfers(prior,domain)
    x,y,w,ids = training(ref,panels,prior,q)
    pooled = regressions(x,y,w)
    normal_pressure()
    matched = np.array([s.startswith(domain+"_") for s in SOURCES])[ids]
    specific = regressions(x[matched],y[matched],w[matched])
    return Trained(q,np.vstack((ref.external,direct)),np.column_stack((ref.annotations,summary)),(pooled,specific))


def inputs(experiment,pin):
    root = INPUTS/experiment/"issued"
    note = receipt(safe(root,"issued.json"),pin)
    expected = {f"{site}_{j}.npz" for site,n in SITES[experiment].items() for j in range(n)}
    require(note["study"]==816 and note["synthetic"] is False and note["experiment"]==experiment
            and note["sites"]==SITES[experiment] and set(note["files"])==expected
            and all(re.fullmatch("[0-9a-f]{64}",v) for v in [note["acquisition"],*note["files"].values()]),
            "Unexpected controls")
    return root,note["files"]


def load_pair(root,name,pin,ref):
    with np.load(checked(root,name,pin),allow_pickle=False) as f:
        require(set(f)=={"common","chromosome","groups","pair"},"Expected one pair only")
        axis,chrom,groups,pair = f["common"],f["chromosome"],f["groups"],f["pair"]
    validate_axis(axis,chrom,groups,ref)
    require(pair.shape==(len(axis),2) and pair.dtype.kind in "iuf" and np.isfinite(pair).all()
            and (pair>=0).all() and (pair<2**53).all() and (pair==np.floor(pair)).all(),"Invalid counts")
    return axis,chrom,groups,pair


def save(folder,axis,chrom,groups,predictions,n):
    require(predictions.shape==(len(METHODS),len(axis),n) and np.isfinite(predictions).all(),
            "Invalid prediction bank")
    folder.mkdir()
    path = folder/"forecasts.npz"
    entries = dict(common=axis,chromosome=chrom,groups=groups,labels=METHODS,predictions=predictions)
    with path.open("xb") as f:
        np.savez_compressed(f,**entries)
    with np.load(path,allow_pickle=False) as f:
        require(set(f)==set(entries),"Packet fields changed")
        for key,row in entries.items():
            np.testing.assert_array_equal(f[key],row)
    return sha(path)


def preflight(lock):
    manifest = checked(ROOT,"frozen.sha256",lock)
    items = {}
    for line in manifest.read_text().splitlines():
        pin,name = line.split("  ",1)
        require(name not in items,"Duplicate manifest entry")
        checked(ROOT,name,pin)
        items[name] = pin
    code = stamp()
    require(items.get("plan.md")==code[CODE[0]]==PLAN and "program.json" in items
            and json.loads((ROOT/"program.json").read_bytes())==code
            and all(items.get("repo/"+k)==v for k,v in code.items()),"Changed code inventory")
    return code


def predict_site(trained,ref,folder,files,site,n):
    """No other index or panel is passed to the predictor. Only finished estimates are stacked."""
    columns = []
    for j in range(n):
        name = f"{site}_{j}.npz"
        axis,chrom,groups,pair = load_pair(folder,name,files[name],ref)
        if not columns:
            first = axis
        require(np.array_equal(first,axis),"Changed rotation roster")
        columns.append(trained.predict(axis,groups,pair))
        del pair
    return axis,chrom,groups,np.stack(columns,axis=2)


def release(experiment,pin,lock,*,authorized=False):
    require(authorized is True and experiment in SITES,"Require separate instruction")
    code = preflight(lock)
    folder,files = inputs(experiment,pin)
    out = ROOT/experiment/"predictions"
    out.mkdir(parents=True)
    ref = reference()
    saved = {}
    first = None
    for setting,q in SETTINGS.items():
        historical_panels = source_panels(ref,setting)
        trained = fit(ref,historical_panels,q,DOMAIN[experiment])
        for site,n in SITES[experiment].items():
            normal_pressure()
            axis,chrom,groups,prediction = predict_site(trained,ref,folder,files,site,n)
            if first is None:
                first = axis
            require(np.array_equal(axis,first),"Inconsistent common genes")
            key = site+"_"+setting
            saved[key+"/forecasts.npz"] = save(out/key,axis,chrom,groups,prediction,n)
            del prediction
        del trained,historical_panels
    require(code==preflight(lock) and inputs(experiment,pin)==(folder,files),"Inputs changed")
    ledger = dict(study=817,experiment=experiment,plan=PLAN,code=code,inputs=pin,lock=lock,
                  methods=METHODS,synthetic=False,files=saved)
    with (out/"issued.json").open("x") as stream:
        print(json.dumps(ledger,allow_nan=False,indent=2,sort_keys=True),file=stream)
    return sha(out/"issued.json")
