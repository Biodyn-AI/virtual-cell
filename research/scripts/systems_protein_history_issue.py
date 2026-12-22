"""Issue study 734 histories. One process sees a single 712 donor combination."""
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from scripts import systems_protein_transfer_controls as ctl
from scripts import systems_protein_transfer_inputs as views
from scripts import systems_rna_history as history
from scripts.systems_protein_transfer_inputs import digest, require
from vhcell import systems_protein_history as dynamics


PLAN = "0e39fda20659594dcc2dd6c3fd91970877b5633f60867020a6db66445d0b6e2a"
ARCHIVES = {
    "rna-history":"71940f5fdbb2e9b0d92070087605430e941baaec457f5ad67559c4d0fd02740e",
    "response-clock":"364d8f062c690e164b77bc7a2e32b3d0375d712a8eb16b06c0276e6d9543a3d1",
    "stability":"6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574",
    "reference-genes":"1988f5577574630ded40ea26101aa02bb532113af3a4f7961bee648d58872a7b",
}
SAMPLES = tuple(site+".npz" for site in views.SITES)
MEMBERS = {"rna-history":SAMPLES,"response-clock":(*SAMPLES,"clocks.npz"),
           "stability":("stability.npz",),"reference-genes":("reference.npz",)}
MODES = ("history","endpoint","scramble","diagonal","sustained","constant","no_clock")
RAW = ("kinetic","end_kinetic","scrambled_kinetic","common","lag","fast","slow",
       "sustained_kinetic","linear","rna_tenth")
CONTROLS = ("ridge","full_ridge","boost","square","extra","offset","paired","interpolated",
            "bank","split")
LABELS = (*MODES,"no_match","no_context","shuffled_match",*RAW,"matched_raw",*CONTROLS)
CODE = [*history.CODE,"src/vhcell/systems_protein_history.py","scripts/systems_protein_history_issue.py",
        "scripts/systems_protein_transfer_controls.py","tests/test_systems_protein_history.py",
        "tests/test_systems_protein_history_issue.py"]


def _design(paths,prior):
    p = paths["kinetic"]
    return np.column_stack((p,*(paths[k]-p for k in ("fast","slow","common","lag","end")),prior-p))


def features(public,packet,site,*,rna_h,protein_h,hrt,bio,clock):
    """Caller passes only public data, even when building donor features."""
    require(set(public)==set(views.INPUT),"No labels or coverage in feature computation")
    history.validate(packet,public,site)
    t = packet["minutes"]/60.
    y = packet["log2fc"]
    shared = site=="Boston"

    def path(values,*,hours=t,half=protein_h,common_error=shared,sustained=False):
        return dynamics.paths(values,hours,hrt,rna_h,half,shared=common_error,sustained=sustained)

    full = path(y)
    others = dict(endpoint=path(y[:,[-1]],hours=t[[-1]],common_error=False),
                  scramble=path(dynamics.scramble(y,hrt)),diagonal=path(y,common_error=False) if shared else full,
                  sustained=path(y,sustained=True),constant=path(y,half=np.full(len(y),24.)))
    forms = {"history":_design(full,clock[:,0])}
    forms.update({k:_design(v,clock[:,0]) for k,v in others.items()})
    forms["no_clock"] = _design(others["constant"],clock[:,5])
    plain = {k:full[k] for k in ("kinetic","common","lag","fast","slow","linear")}
    plain.update(end_kinetic=others["endpoint"]["kinetic"],scrambled_kinetic=others["scramble"]["kinetic"],
                 sustained_kinetic=others["sustained"]["kinetic"],rna_tenth=.1*full["end"])
    prior = ctl.features(public,bio)
    h = np.column_stack((*full.values(),clock[:,[0,5]],np.log2(rna_h/4.),np.log2(protein_h/24.)))
    expanded = np.column_stack((h,prior["annotated"]))
    return dict(valid=public["valid"],rna=prior["rna"],forms=forms,plain=plain,base=full["kinetic"],
                block=np.unique(public["chromosome"],return_inverse=True)[1]%5,
                compact=h,annotated=expanded,interp=full["interp"],
                bank=np.column_stack((expanded,public["predictions"].T,clock)))


def controls(test,donors):
    def pooled(key):
        return np.concatenate([d[key][d["mask"]] for d in donors])

    weights = [np.ones(d["mask"].sum()) for d in donors]
    y,w = pooled("y"),ctl.balance(weights)
    x,q = pooled("annotated"),test["annotated"]
    out = dict(ridge=ctl.ridge(pooled("compact"),y,w,test["compact"],128.,robust=True),
               full_ridge=ctl.ridge(x,y,w,q,512.,robust=True),
               boost=ctl._tree(x,y,w,q),square=ctl._tree(x,y,w,q,"squared_error"),
               extra=ctl._tree(x,y,w,q,"extra"),
               offset=test["base"]+ctl._tree(x,y-pooled("base"),w,q),
               interpolated=ctl._tree(pooled("interp"),y,w,test["interp"]),
               bank=ctl.ridge(pooled("bank"),y,w,test["bank"],1024.,robust=True))
    separate,paired = [],[]
    for i,dest in enumerate(donors):
        source = donors[1-i]
        observed = dest["mask"]
        values = dest["y"][observed]
        separate.append(ctl.ridge(dest["compact"][observed],values,weights[i],test["compact"],128.,robust=True))
        paired.append(ctl._tree(ctl.pair_features(dest,source)[observed],values,weights[i],
                                ctl.pair_features(test,source)))
    out.update(split=np.mean(separate,axis=0),paired=np.mean(paired,axis=0))
    return out


def fit(features_by_site,labels):
    require(len(features_by_site)==3 and len(labels)==2 and all(set(r)=={"y","mask"} for r in labels),
            "Only two training programs")
    query,*training = features_by_site
    y,mask = (np.stack([r[k] for r in labels]) for k in ("y","mask"))
    for d,valid in zip(training,mask,strict=True):
        require(np.array_equal(query["block"],d["block"]) and not (valid&~d["valid"]).any(),"Donor mask")
    out = dict(query["plain"])
    info = {}
    for mode in (*MODES,"no_context"):
        key = "history" if mode=="no_context" else mode
        x = np.stack([d["forms"][key] for d in training])
        f = dynamics.predict(x,y,mask,query["block"],query["forms"][key],local=mode!="no_context")
        out[mode] = f["history"]
        info[mode] = dict(v=f["v"],coefficients=f["coefficients"])
        if mode=="history":
            out["no_match"] = f["no_match"]
            valid = np.flatnonzero(query["valid"])
            perm = np.random.default_rng(735).permutation(valid)
            out["shuffled_match"] = f["no_match"].copy()
            out["shuffled_match"][valid] += (f["history"]-f["no_match"])[perm]
            update,_ = dynamics.effect(y-x[:,:,0],mask)
            out["matched_raw"] = query["base"]+update
    out.update(controls(query,[{**d,**r} for d,r in zip(training,labels,strict=True)]))
    require(set(out)==set(LABELS),"Incomplete competitor bank")
    estimates = np.stack([out[k] for k in LABELS])
    estimates[:,~query["valid"]] = 0.
    require(np.isfinite(estimates).all(),"Non-finite history forecasts")
    return estimates,info


def study(root,key):
    return root.parent/("2026-12-18-systems-"+key)/"issued"


def permitted(root,held):
    public,allowed = ctl.paths(root,held)
    for key in ARCHIVES:
        allowed.update(study(root,key)/f for f in ("issued.json",*MEMBERS[key]))
    return public,allowed


def resources(root):
    values = {}
    for tag,pin in ARCHIVES.items():
        folder = study(root,tag)
        report = views._json(folder/"issued.json",pin)
        values[tag] = {k:views._read(folder/k,report["files"][k]) for k in MEMBERS[tag]}
    return values


def inputs(root,public,ordered):
    refs = resources(root)
    genes = public[ordered[0]]["genes"]
    hrt = refs["reference-genes"]["reference.npz"]
    clocks = refs["response-clock"]["clocks.npz"]
    decay = refs["stability"]["stability.npz"]
    for row in (hrt,clocks,decay):
        np.testing.assert_array_equal(row["genes"],genes)
    require(hrt["names"][0]=="gene" and hrt["flags"][:,0].sum()==2174,"Reference mismatch")
    half = decay["rna_half_min"]
    bio = ctl.load_annotations(root,genes)
    args = dict(rna_h=np.where(np.isnan(half),4.,half/60.),protein_h=np.exp2(clocks["location"])/60.,
                hrt=hrt["flags"][:,0],bio=bio)
    blocks = []
    for site in ordered:
        p = public[site]
        old = refs["response-clock"][site+".npz"]
        require(np.array_equal(old["genes"],genes) and np.array_equal(old["valid"],p["valid"])
                and old["names"][0]=="marginal" and old["names"][5]=="common","Clock misalignment")
        blocks.append(features(p,refs["rna-history"][site+".npz"],site,clock=old["protein"].T,**args))
    return blocks


def identity(root):
    require(digest(root/"plan.md")==digest(Path("docs/repeat_systems_protein_history_plan.md"))==PLAN,
            "Changed 734 plan")
    return dict(study=734,plan=PLAN,code={k:digest(Path(k)) for k in CODE},archives=ARCHIVES,
                public=history.PUBLIC,labels=list(LABELS),annotations=json.loads(json.dumps(ctl.RESOURCES)),
                numpy=np.__version__,sklearn=sklearn.__version__)


def worker(root,held,pin):
    directory,allowed = permitted(root,held)
    folder = root/"issued"
    out,receipt = folder/(held+".npz"),folder/(held+".json")
    require(held in views.SITES and not out.exists() and not receipt.exists(),"Invalid fold")
    opened = set()
    sys.addaudithook(ctl.guard(root,allowed,opened,{out,receipt}))
    require(identity(root)==views._json(root/"freeze.json",pin),"Code changed after freeze")
    # Open only the three RNA views and annotations during feature construction.
    public = views.rna_views(directory,history.PUBLIC)
    ordered = [held]+[k for k in views.SITES if k!=held]
    permitted_donors = {directory/"folds"/held/(k+".npz") for k in ordered[1:]}
    with threadpool_limits(limits=1):
        blocks = inputs(root,public,ordered)
        require(opened==allowed-permitted_donors,"Unexpected feature access")
        query,training = views.training_view(directory,held,history.PUBLIC)
        require(opened==allowed and tuple(training)==tuple(ordered[1:]),"Unexpected donor access")
        estimates,fit_record = fit(blocks,[dict(mask=d["mask"],y=d["y"]) for d in training.values()])
    packet = {k:query[k] for k in ("genes","chromosome","valid","minutes")}
    packet.update(names=np.array(LABELS),predictions=estimates)
    document = dict(study=734,held=held,training=ordered[1:],lock=pin,fit=fit_record,
                    opened=sorted(str(p.relative_to(root.parent)) for p in opened),sha256=views._save(out,packet))
    views._write(receipt,document)


def seal(root,pin):
    doc = identity(root)
    require(doc==views._json(root/"freeze.json",pin),"Freeze mismatch")
    folder = root/"issued"
    public = views.rna_views(root.parent/"2026-12-18-systems-protein-transfer-inputs",history.PUBLIC)
    files,workers = {},{}
    for site in views.SITES:
        log = folder/(site+".json")
        record = json.loads(log.read_bytes())
        paths = {root.parent/k for k in record["opened"]}
        require(paths==permitted(root,site)[1] and record["held"]==site and record["lock"]==pin
                and set(record["training"])==set(views.SITES)-{site},"Changed access inventory")
        filename = site+".npz"
        packet = views._read(folder/filename,record["sha256"])
        x = packet["predictions"]
        require(np.array_equal(packet["names"],LABELS) and x.shape==(len(LABELS),views.N)
                and np.isfinite(x).all() and not x[:,~packet["valid"]].any()
                and all(np.array_equal(packet[k],public[site][k]) for k in ("genes","valid","minutes","chromosome")),
                "Axis or forecast error")
        workers[site],files[filename] = digest(log),record["sha256"]
    views._write(folder/"issued.json",dict(**doc,files=files,workers=workers,lock=pin,nominee=LABELS[0]))


if __name__=="__main__":
    path = Path(sys.argv[1]).resolve()
    mode = sys.argv[2]
    if mode=="freeze":
        views._write(path/"freeze.json",identity(path))
    elif mode=="seal":
        seal(path,sys.argv[3])
    else:
        worker(path,mode,sys.argv[3])
