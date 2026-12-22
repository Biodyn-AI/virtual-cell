"""Study 821. Direct conventional fits on exactly the historical 818 feature blocks."""
from dataclasses import dataclass
import json

import numpy as np
import torch
import xgboost as xgb

from scripts import systems_redistribution_blind_model as old
from scripts.systems_serum_reader import BASE, REPO, receipt, require, safe
from scripts.systems_serum_test import normal_pressure, sha, write


ROOT = BASE/"2026-12-18-systems-redistribution-transfer-controls"
PLAN = "d1527849da157e7f2f11d06719479e65266759f40248318425ac6611a85c0187"
PROGRAM = "4de8893189276b3d16fa46f795c9541fff935687d39f674fb0418a91e3434f97"
REFERENCE = "c83bfad31fb7a962ba7abc52390e8659ec381ad14681d29290a972c96b089659"
PATHS = ("docs/repeat_systems_redistribution_transfer_controls_plan.md",
         "scripts/systems_redistribution_transfer_controls.py","tests/test_systems_redistribution_transfer_controls.py")
DOMAIN = {"state":(0,1),"drug":(4,5)}
SEEDS = (821,1821)
GROUPS = ("pooled","domain","source")
METHODS = [f"atlas_{group}_{kind}" for group in GROUPS for kind in ("ridge","boost","flat")]
METHODS += [f"atlas_{group}_mean" for group in GROUPS]


def stamp():
    previous = receipt(old.ROOT/"program.json",PROGRAM)
    require(all(sha(safe(REPO,key))==pin for key,pin in previous.items()),"Changed 818 dependency")
    return {**previous,**{key:sha(safe(REPO,key)) for key in PATHS}}


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def reference():
    chrom,(transcript,atlas) = old.reference()
    require(transcript.shape==(19301,350) and atlas.shape==(19301,428),"Missing 818 feature block")
    # Use the same single-precision cast that precedes the 818 neural encoders.
    return chrom,np.column_stack((transcript,atlas)).astype(np.float32)


def cached_reference():
    """Avoid rebuilding the full 818 annotation graph in the regression process."""
    path = safe(ROOT,"reference.npz")
    require(sha(path)==REFERENCE,"Changed reference cache")
    with np.load(path,allow_pickle=False) as archive:
        return archive["chromosome"],archive["features"]


@dataclass
class Table:
    """Keep 778 static features once per gene. Materialize only the requested rows."""
    ref: np.ndarray
    gene: np.ndarray
    assay: np.ndarray
    y: np.ndarray
    w: np.ndarray
    center: np.ndarray
    spread: np.ndarray
    scale: float
    repeats: np.ndarray

    def rows(self,indices):
        return np.column_stack((self.assay[indices],self.ref[self.gene[indices]]))


def prepare(panels,ref):
    require(len(panels)>0 and ref.ndim==2 and ref.dtype==np.float32,"Missing features")
    for axis,x,y in panels:
        require(x.shape==(len(axis),x.shape[1],6) and x.shape[1] in (2,3,4)
                and y.shape==(*x.shape[:2],5) and np.isfinite(y).all() and np.isfinite(x).all()
                and np.all(axis[1:]>axis[:-1]) and 0<=axis[0]<=axis[-1]<len(ref),"Invalid history")
    repeats = np.concatenate([np.full(len(axis),x.shape[1]) for axis,x,_ in panels])
    gene = np.repeat(np.concatenate([axis for axis,_,_ in panels]),repeats)
    weights = np.repeat(1./repeats,repeats)
    targets = np.concatenate([y[:,:,0].ravel() for _,_,y in panels])
    scale = max(.001,1.4826*np.median(np.abs(targets)))
    obs = old.model._smooth_terms(np.vstack([x.reshape(-1,6) for _,x,_ in panels]))
    center,spread = obs.mean(0),obs.std(0).clip(min=.05)
    obs -= center
    obs /= spread
    np.clip(obs,-5.,5.,out=obs)
    return Table(ref,gene,obs.astype(np.float32),np.clip(targets/scale,-25.,25.),
                 weights/weights.mean(),center,spread,scale,repeats)


def ridge(table,batch=2048):
    width = 1+table.assay.shape[1]+table.ref.shape[1]
    gram = np.eye(width)*(.03*len(table.y))
    gram[0,0] = 0.
    rhs = np.zeros(width)
    for begin in range(0,len(table.y),batch):
        sl = slice(begin,begin+batch)
        weight = np.sqrt(table.w[sl])
        x = np.empty((len(weight),width))
        x[:,0] = 1.
        x[:,1:] = table.rows(sl)
        x *= weight[:,None]
        gram += x.T@x
        rhs += x.T@(table.y[sl]*weight)
    return np.linalg.solve(gram,rhs)


def shards(n):
    return np.array_split(np.random.default_rng(821).permutation(n),(n+99999)//100000)


class Batches(xgb.DataIter):
    """Stream rows to the CPU histogram builder without an expanded atlas matrix."""
    def __init__(self,table,indices):
        super().__init__(release_data=True)
        self.table,self.indices = table,indices
        self.reset()

    def reset(self):
        self.cursor = 0

    def next(self,input_data):
        idx = self.indices[self.cursor:self.cursor+4096]
        if not len(idx):
            return False
        self.cursor += len(idx)
        input_data(data=self.table.rows(idx),label=self.table.y[idx],weight=self.table.w[idx])
        return True


def boost(table,rounds):
    fitted = []
    for j,idx in enumerate(shards(len(table.y))):
        normal_pressure()
        batch = Batches(table,idx)
        matrix = xgb.QuantileDMatrix(batch,nthread=1,max_bin=32)
        params = dict(objective="reg:absoluteerror",tree_method="hist",device="cpu",nthread=1,
                      eta=.075,max_depth=4,min_child_weight=96,reg_lambda=1.,max_bin=32,
                      subsample=1.,colsample_bytree=.5,seed=821+j)
        tree = xgb.train(params,matrix,num_boost_round=rounds)
        fitted.append((table.w[idx].sum()/len(table.y),tree))
        del batch,matrix
    return fitted


def flat(table,seed,epochs):
    """Match the 818 absolute-error schedule with variable rotation counts by source."""
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    net = old.model.Response([table.assay.shape[1]+table.ref.shape[1]],flat=True)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.035)
    starts = np.cumsum(table.repeats)-table.repeats
    offset = gen.integers(table.repeats)
    for epoch in range(epochs):
        if epoch==epochs*3//4:
            optimizer.param_groups[0]["lr"] = .001
        order = gen.permutation(len(starts))
        for begin in range(0,len(order),512):
            rows = order[begin:begin+512]
            batch = starts[rows]+(offset[rows]+epoch)%table.repeats[rows]
            output = net([torch.from_numpy(table.rows(batch))])
            loss = old.model.objective(output,old.model.tensor(table.y[batch,None]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
    return net.eval()


@dataclass
class Fit:
    center: np.ndarray
    spread: np.ndarray
    scale: float
    beta: np.ndarray
    trees: list
    flat: list

    @torch.no_grad()
    def predict(self,view,ref):
        require(view.shape==(len(ref),6) and np.isfinite(view).all(),"Expected one control view")
        z = old.model._smooth_terms(view)
        assay = np.clip((z-self.center)/self.spread,-5.,5.).astype(np.float32)
        out = np.empty((3,len(ref)))
        for begin in range(0,len(ref),2048):
            sl = slice(begin,begin+2048)
            x = np.column_stack((assay[sl],ref[sl]))
            out[0,sl] = x@self.beta[1:]+self.beta[0]
            out[1,sl] = sum(w*tree.inplace_predict(x).astype(float) for w,tree in self.trees)
            out[2,sl] = np.mean([net([torch.from_numpy(x)]).numpy()[:,0].astype(float)
                                 for net in self.flat],axis=0)
        return out*self.scale


def fit(table,epochs=15,rounds=72):
    normal_pressure()
    return Fit(table.center,table.spread,table.scale,ridge(table),
               boost(table,rounds),[flat(table,seed,epochs) for seed in SEEDS])


def typical(panels,n):
    values = np.full((len(panels),n,2),np.nan)
    for k,(axis,x,_) in enumerate(panels):
        values[k,axis] = np.median(x[:,:,:2],axis=1)
    return values


def combine(pooled,domain,source,typical_controls,x,task):
    """Same control similarity, missing-gene fallback and context weights as 818."""
    distance = np.abs(x[None,:,:2]-typical_controls).mean(2)
    similarity = .25+.75*np.exp(-np.nan_to_num(distance,nan=np.inf))
    weights = old.model.weights(similarity,task,1)[0]
    blended = np.sum(source*weights[:,None],axis=0)
    predictions = [pooled,domain,blended]
    return np.vstack((*predictions,*(v.mean(0) for v in predictions)))


def train(panels,ref,*,epochs=15,rounds=72):
    require(len(panels)==6,"Six sources required")
    def subset(indices):
        normal_pressure()
        return fit(prepare([panels[i] for i in indices],ref),epochs,rounds)
    pooled = subset(range(6))
    domains = {task:subset(indices) for task,indices in DOMAIN.items()}
    models = [subset([i]) for i in range(6)]
    return pooled,domains,models,typical(panels,len(ref))


def predict(models,ref,task,axis,groups,pair,q):
    pooled,domains,individual,controls = models
    view = old.view(pair,groups,q)
    context = ref[axis]
    source = np.stack([model.predict(view,context) for model in individual])
    return combine(pooled.predict(view,context),domains[task].predict(view,context),
                   source,controls[:,axis],view,task)


def save(folder,axis,chrom,groups,predictions):
    require(predictions.shape in ((12,len(axis),2),(12,len(axis),3))
            and np.isfinite(predictions).all(),"Invalid estimates")
    folder.mkdir(parents=True)
    path = folder/"forecasts.npz"
    packet = dict(common=axis,chromosome=chrom,groups=groups,labels=METHODS,predictions=predictions)
    with path.open("xb") as f:
        np.savez_compressed(f,**packet)
    with np.load(path,allow_pickle=False) as saved:
        require(set(saved)==set(packet),"Incomplete archive")
        for key,value in packet.items():
            np.testing.assert_array_equal(saved[key],value)
    return sha(path)


def preflight(lock):
    require(sha(safe(ROOT,"frozen.sha256"))==lock,"Unregistered freeze")
    code = old.controls.preflight(ROOT,lock)
    require(code==stamp() and code[PATHS[0]]==sha(ROOT/"plan.md")==PLAN,"Changed method")
    old.controls.preflight(old.controls.ROOT,old.INPUT_LOCK)
    return code


def release(pins,lock,*,authorized=False):
    require(authorized is True and pins==old.PINS,"Two authorized input pins required")
    code = preflight(lock)
    configure()
    require(all(not (ROOT/task).exists() for task in pins),"Existing release")
    chrom,ref = cached_reference()
    ledgers = {task:{} for task in pins}
    for setting,q in old.SETTINGS.items():
        normal_pressure()
        panels = [old.source(tag,site,chrom,q) for tag,site in old.SOURCES]
        models = train(panels,ref)
        del panels
        for task,sites in old.controls.SITES.items():
            home,files = old.inputs(task)
            for site,n in sites.items():
                normal_pressure()
                first,columns = None,[]
                for k in range(n):
                    name = f"{site}_{k}.npz"
                    axis,groups,pair = old.load_pair(home/name,files[name],chrom)
                    if first is None:
                        first = axis
                    require(np.array_equal(first,axis),"Changed coding genes")
                    columns.append(predict(models,ref,task,axis,groups,pair,q))
                    del pair
                label = site+"_"+setting
                folder = ROOT/task/"predictions"/label
                ledgers[task][label+"/forecasts.npz"] = save(folder,axis,chrom[axis],groups,np.stack(columns,axis=2))
                print("Verified",task,label,flush=True)
        del models
    require(code==preflight(lock),"Changed execution")
    issued = {}
    for task,files in ledgers.items():
        old.inputs(task)
        ledger = dict(study=821,experiment=task,plan=PLAN,code=code,inputs=pins[task],lock=lock,
                      methods=METHODS,synthetic=False,files=files)
        issued[task] = write(ROOT/task/"predictions/issued.json",ledger)
    return issued
