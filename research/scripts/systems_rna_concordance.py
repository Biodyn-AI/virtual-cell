"""Study 717. Prefix-specific evidence for shared RNA trajectories."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_processing_controls as previous
from scripts.systems_promoters_issue import REPO, digest, guard, resources
from vhcell.systems_cell import CLOCKS


PLAN = "f25cae41793cd7724711eddd4fdac2cf0cb11e001939a7413b16cb7a5a1e3bcd"
ARCH = "1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b"
MODES = ("main","no_introns","no_exons","no_nuclear","no_order","shuffle","exon_only",
         "equal_prior","uniform","shared","frozen","no_artifact","hold")
CLASSES = ("quiet","shared","separate","discordant_introns","array_offset")
NAMES = tuple(f"concord_{name}_{mode}" for name in previous.MAPS for mode in MODES)
ANCHORS = np.asarray(previous.POST)
CODE = (*previous.CODE,"scripts/systems_rna_concordance.py",
        "tests/test_systems_rna_concordance.py","docs/repeat_systems_rna_concordance_plan.md")


def shape(time,mature):
    """Three sustained and three pulse profiles, with two maturation rates each."""
    t = np.maximum(0.,np.asarray(time)[...,None])
    k = np.log(2.)/np.array([30.,150.])

    def exponential(s,rate):
        raw = np.exp(-rate*s)
        if mature:
            return k/(k-rate)*(raw-np.exp(-k*s))
        return np.broadcast_to(raw,(*s.shape[:-1],2))

    profiles = []
    for onset in (0.,40.,120.):
        s = np.maximum(0.,t-onset)
        profiles.append(exponential(s,0.)-exponential(s,1./15.))
    for duration in (35.,120.,360.):
        peak = 4**(-1./3)-4**(-4./3)
        profiles.append((exponential(t,1./duration)-exponential(t,4./duration))/peak)
    return np.concatenate(profiles,axis=-1)


def shuffle(chromosome,delay,available):
    """Keep intronic assays together, preserving support and chromosome splits."""
    strata = {}
    band = np.digitize(delay,[5.,15.,45.])
    for i,chrom in enumerate(chromosome):
        key = (chrom,tuple(available[1:,i]),band[i])
        strata.setdefault(key,[]).append(i)
    rng = np.random.default_rng(717)
    ids = np.arange(len(chromosome))
    for key in sorted(strata):
        rows = strata[key]
        ids[rows] = rng.permutation(rows)
    return ids


def channel(y,cov,minutes,delay,train,*,take=None,order=None,mature=False,gain=1.):
    """Lower-triangular whitening. A row uses only its current and previous clocks."""
    usable = np.isfinite(y[:,0])
    if not np.array_equal(np.isfinite(y),np.broadcast_to(usable[:,None],y.shape)):
        raise ValueError("Partial source series")
    if not usable.any():
        return {}
    if not (train&usable).any():
        raise ValueError("No training center")
    centered = y-np.median(y[train&usable],axis=0)
    if take is not None:
        usable &= take
    if order is not None:
        centered,cov,usable = centered[order],cov[order],usable[order]
    rows = np.flatnonzero(usable)
    L = np.linalg.cholesky(cov[rows])
    basis = shape(np.asarray(minutes)[None,:]-delay[rows,None],mature)*gain
    matrix = np.concatenate((basis,np.ones((*basis.shape[:2],1)),centered[rows,:,None]),axis=2)
    stream = {}
    for j,time in enumerate(minutes):
        matrix[:,j] -= np.einsum("ni,nip->np",L[:,j,:j],matrix[:,:j])
        matrix[:,j] /= L[:,j,j,None]
        stream[time] = rows,matrix[:,j,:-1],matrix[:,j,-1]
    return stream


def observations(q,pol,mark,delay,train,perm):
    """Assemble disjoint channels. Each contributes only at its measured anchors."""
    curves = q["log2fc"][:,:,1:]
    both = np.isfinite(curves[2:, :,0]).all(0)
    streams = {key:[] for key in ("e","i","n","i_flat","n_flat","i_shuffle")}
    for j,position in enumerate((1.,.5,.25,.75)):
        take = None if j==0 else (~both if j==1 else both)
        baseline = q["control_omissions"][j,:,1:]
        dev = baseline-baseline.mean(2,keepdims=True)
        cov = (2./3)*(dev@dev.transpose(0,2,1))
        idx = np.arange(len(ANCHORS))
        extra = q["mad"][j,:,1:]**2/np.maximum(q["retained"][j],1)[:,None]
        cov[:,idx,idx] = q["variance"][j,:,1:]+extra+(.09 if j==0 else .17)**2
        if not j:
            streams["e"].append(channel(curves[j],cov,ANCHORS,delay+2.5,train,mature=True))
            continue
        for key in ("i","i_flat","i_shuffle"):
            fraction = .5 if key=="i_flat" else position
            streams[key].append(channel(curves[j],cov,ANCHORS,delay*fraction+2.5,train,
                                       take=take,order=perm if key=="i_shuffle" else None))

    for assay,j,position in ((pol,1,.25),(pol,3,.75),(mark,0,0.)):
        times = assay["minutes"]
        clocks = np.unique(times)
        grouped = np.column_stack([assay["counts"][j][:,times==t].sum(1) for t in clocks])
        noise = 1./((1.+grouped)*np.log(2.)**2)
        cov = noise[:,0,None,None]+np.eye(len(clocks)-1)[None]*(noise[:,1:,None]+.30**2)
        for key in ("n","n_flat"):
            fraction = .5 if key=="n_flat" and position else position
            streams[key].append(channel(assay["log2fc"][j],cov,clocks[1:],delay*fraction,
                                         train,gain=1. if position else .5))
    return streams


def prefixes(streams,n):
    """Two sufficient statistics per template. Column 13 is a constant array offset."""
    cumulative = {k:np.zeros((n,2,13)) for k in streams}
    for clock in ANCHORS:
        for key,channels in streams.items():
            for measurements in channels:
                if clock in measurements:
                    rows,x,y = measurements[clock]
                    cumulative[key][rows,0] += x*x
                    cumulative[key][rows,1] += x*y[:,None]
        yield cumulative


def integrate(q,z,held):
    """Marginalize the amplitude and return its posterior moments by shape."""
    variances = np.array([.25**2,1.25**2])
    gain = q[:,:,None]*variances
    u = variances/(1.+gain)
    mean = z[:,:,None]*u
    log = .5*(z[:,:,None]*mean-np.log1p(gain))
    peak = log.max(axis=(1,2))
    masses = np.exp(log-peak[:,None,None])
    constant = masses.sum(axis=(1,2))
    evidence = peak+np.log(constant/(2*q.shape[1]))
    weights = masses[held]/constant[held,None,None]
    loc = mean[held]
    return evidence,(weights*loc).sum(2),(weights*(loc**2+u[held])).sum(2)


def learn_prior(logs,train):
    """Empirical frequencies with two pseudocounts per component, training rows only."""
    if not train.any() or not np.isfinite(logs).all():
        raise ValueError("Incomplete likelihood")
    log = logs[train]
    mass = np.exp(log-log.max(1,keepdims=True))
    prior = np.full(log.shape[1],1./log.shape[1])
    for _ in range(32):
        posterior = mass*prior
        counts = (posterior/posterior.sum(1,keepdims=True)).sum(0)
        prior = (counts+2.)/(len(log)+2.*len(prior))
    return prior


def normalize(log):
    p = np.exp(log-log.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def explanations(stats,held):
    """Factorized evidence permits independent shape, timing and amplitude by group."""
    cache = {}

    def evidence(*keys,artifact=False):
        key = tuple(k for k in keys if k)
        if (key,artifact) not in cache:
            totals = sum((stats[k] for k in key),start=0) if key else np.zeros_like(stats["e"])
            feature = slice(-1,None) if artifact else slice(None,-1)
            cache[key,artifact] = integrate(totals[:,0,feature],totals[:,1,feature],held)
        return cache[key,artifact]

    for e,i,n in (("e","i","n"),("e",None,"n"),(None,"i","n"),("e","i",None),
                  ("e","i_flat","n_flat"),("e","i_shuffle","n"),("e",None,None)):
        shared = evidence(e,i,n)
        exon = evidence(e)
        linked = evidence(e,n)
        logs = np.column_stack((np.zeros(len(held)),shared[0],exon[0]+evidence(i,n)[0],
                                linked[0]+evidence(i)[0],evidence(e,i,artifact=True)[0]+evidence(n)[0]))
        support = np.column_stack([stats[k][:,0,-1]>0 if k else np.zeros(len(held),bool)
                                   for k in (e,i,n)])
        moments = np.stack([np.stack(group[1:],axis=-1) for group in (shared,exon,linked)],axis=1)
        yield logs,support,moments

def fold(q,pol,mark,delay,chromosome,held):
    """Issue only one fold. Labels from future clocks are outside every prefix."""
    available = np.isfinite(q["log2fc"][:,:,1])
    perm = shuffle(chromosome,delay,available)
    if held.dtype!=bool or not np.array_equal(held[perm],held):
        raise ValueError("Invalid chromosome block")
    streams = observations(q,pol,mark,delay,~held,perm)
    n = held.sum()
    forecasts = np.zeros((len(MODES),len(CLOCKS),n))
    probability = np.empty((len(ANCHORS),n,5))
    support = np.empty((len(ANCHORS),n,3),bool)
    priors = np.zeros((len(ANCHORS),8,5))
    sd = np.zeros_like(forecasts[0])
    clock = np.array(CLOCKS)
    current = np.searchsorted(ANCHORS,clock,side="right")-1
    for j,stats in enumerate(prefixes(streams,len(held))):
        if len(held)>1000:
            resources()
        idx = np.flatnonzero(current==j)
        basis = shape(clock[idx,None]-delay[held][None]-2.5,True)
        for k,(logs,seen,moments) in enumerate(explanations(stats,held)):
            train = (~held)&seen.any(1)
            priors[j,k] = learn_prior(logs,train)
            weights = normalize(logs[held]+np.log(priors[j,k]))
            # Three classes have nonzero mature moments. The others have point mass at zero.
            mu = np.einsum("gct,hgt->hgc",moments[:,:,:,0],basis)
            forecasts[k,idx] = np.einsum("hgc,gc->hg",mu,weights[:,1:4])
            if k:
                continue
            probability[j] = weights
            support[j] = seen[held]
            second = np.einsum("gct,hgt->hgc",moments[:,:,:,1],basis**2)
            centered = np.einsum("hgc,gc->hg",second,weights[:,1:4])-forecasts[0,idx]**2
            if centered.min() < -1.e-10:
                raise ArithmeticError("Negative predictive variance")
            sd[idx] = np.sqrt(np.maximum(0.,centered))
            priors[j,7,:4] = learn_prior(logs[:,:4],train)
            for tag,w in (("equal_prior",normalize(logs[held])),
                          ("uniform",np.full_like(weights,.2)),
                          ("frozen",probability[0]),
                          ("no_artifact",normalize(logs[held,:4]+np.log(priors[j,7,:4])))):
                forecasts[MODES.index(tag),idx] = np.einsum("hgc,gc->hg",mu,w[:,1:4])
            forecasts[MODES.index("shared"),idx] = mu[:,:,0]
    forecasts[-1] = forecasts[0,np.minimum(np.arange(len(clock)),CLOCKS.index(480))]
    if not np.isfinite(forecasts).all() or not np.isfinite(sd).all():
        raise ValueError("Nonfinite forecasts")
    np.testing.assert_allclose(probability.sum(2),1.,atol=1.e-12,rtol=0.)
    return dict(rna=forecasts,probability=probability,sd=sd,priors=priors,
                support=support,shuffled=perm[held])

def source_paths(base):
    def parent(name):
        return base/("2026-12-18-systems-"+name)/"issued"
    pol = parent("polymerase")
    review = base/"2026-12-18-systems-nascent-review"
    return dict(axis=parent("atlas")/"metadata.npz",nuclear=pol/"issued.json",
                strict=review/"strict.json",wide=parent("nascent")/"issued.json",
                architecture=parent("architecture")/"issued.json",polymerase=pol/"polymerase.npz",
                histone=pol/"histone.npz",primary=review/"strict.npz",
                extended=parent("nascent")/"nascent.npz",mane=parent("architecture")/"architecture.npz")


def authenticate(paths):
    pins = dict(axis=previous.nuclear.AXIS,nuclear=previous.nuclear.SOURCE,wide=previous.WIDE,
                strict=previous.STRICT,architecture=ARCH)
    inputs = {k:digest(path) for k,path in paths.items()}
    for key,value in pins.items():
        if inputs[key]!=value:
            raise ValueError("Source changed at "+key)
    receipts = {key:json.loads(paths[key].read_bytes()) for key in pins if key!="axis"}
    for key,parent in (("polymerase","nuclear"),("histone","nuclear"),("primary","strict"),
                       ("extended","wide"),("mane","architecture")):
        if inputs[key]!=receipts[parent]["files"][paths[key].name]:
            raise ValueError("Prior packet mismatch")
    if (receipts["strict"]["source"]!=pins["wide"] or receipts["wide"]["axis"]!=pins["axis"]
            or receipts["nuclear"]["pins"]["metadata.npz"]!=pins["axis"]
            or receipts["architecture"]["inputs"]["metadata.npz"]!=pins["axis"]):
        raise ValueError("Mismatched priors")
    return inputs,receipts


def issue(base,out):
    paths = source_paths(base)
    output = [out/name for name in ("forecasts.npz","posterior.npz","issued.json")]
    sys.addaudithook(guard([*paths.values(),*output,*(REPO/p for p in CODE)]))
    code = {k:digest(REPO/k) for k in CODE}
    if code[CODE[-1]]!=PLAN:
        raise ValueError("Changed registration")
    inputs,receipts = authenticate(paths)
    with np.load(paths["axis"]) as axis,np.load(paths["mane"]) as architecture:
        genes,chrom = axis["genes"],axis["chromosome"]
        np.testing.assert_array_equal(genes,architecture["genes"])
        raw,known = architecture["genomic_span_nt"],architecture["valid"]
        if len(set(genes))!=19301 or genes.shape!=chrom.shape or known.sum()!=18967:
            raise ValueError("Unexpected gene roster")
        delay = np.where(known,np.clip(raw/2000.,1.,120.),10.)
    groups = previous.nuclear.folds(chrom)
    banks,errors = [],{}
    for key in previous.nuclear.SOURCE_LAYOUT:
        with np.load(paths[key]) as file:
            bank = dict(file)
        errors[key] = previous.nuclear.verify(bank,genes,key)
        banks.append(bank)
    n = len(genes)
    rna = np.zeros((2,len(MODES),len(CLOCKS),n))
    sd = np.zeros_like(rna[:,0])
    probability = np.empty((2,len(ANCHORS),n,5))
    support = np.empty((2,len(ANCHORS),n,3),bool)
    shuffled = np.empty((2,n),int)
    priors = np.empty((2,4,len(ANCHORS),8,5))
    for j,(label,source) in enumerate(zip(previous.MAPS,("primary","extended"),strict=True)):
        with np.load(paths[source]) as f:
            for k,expected in dict(genes=genes,chromosome=chrom,minutes=[0,*ANCHORS],
                                   channels=["exon","intron","proximal","distal"],
                                   samples=np.array([f"GSM{i}" for i in range(601318,601339)]).reshape(7,3)).items():
                np.testing.assert_array_equal(f[k],expected)
            q = {s:f[s] for s in ("retained","variance","mad","log2fc","omissions","control_omissions")}
        errors[label] = previous.check_channels(q)
        count = np.isfinite(q["log2fc"][:,:,0]).sum(1)
        np.testing.assert_array_equal(count,receipts[label]["coverage"]["genes"])
        for h in range(4):
            resources()
            held = groups==h
            fit = fold(q,*banks,delay,chrom,held)
            rna[j][:,:,held] = fit["rna"]
            sd[j][:,held] = fit["sd"]
            probability[j][:,held] = fit["probability"]
            support[j][:,held] = fit["support"]
            shuffled[j,held] = fit["shuffled"]
            priors[j,h] = fit["priors"]
            print(label,h,held.sum(),"held genes",flush=True)
    if not np.isfinite(rna).all() or rna[:,:,0].any() or len(set(NAMES))!=26:
        raise ValueError("Forecast validation failed")
    arrays = dict(genes=genes,minutes=np.asarray(CLOCKS),names=np.asarray(NAMES),
                  rna=rna.reshape(len(NAMES),len(CLOCKS),n))
    diagnostic = dict(genes=genes,minutes=np.asarray(CLOCKS),anchors=ANCHORS,fold=groups,
                      maps=np.asarray(previous.MAPS),classes=np.asarray(CLASSES),
                      prior_modes=np.asarray((*MODES[:7],"no_artifact")),delay=delay,
                      probability=probability,sd=sd,support=support,priors=priors,shuffled=shuffled)
    if inputs!=authenticate(paths)[0] or code!={k:digest(REPO/k) for k in CODE}:
        raise ValueError("Inputs or implementation changed")
    out.mkdir()
    for path,fields in zip(output[:2],(arrays,diagnostic),strict=True):
        resources()
        with path.open("xb") as f:
            np.savez_compressed(f,**fields)
        with np.load(path,allow_pickle=False) as f:
            for k,tensor in fields.items():
                np.testing.assert_array_equal(f[k],tensor)
    record = dict(study=717,plan=PLAN,nominee=NAMES[0],source=inputs["nuclear"],axis=inputs["axis"],
                  strict=inputs["strict"],wide=inputs["wide"],architecture=inputs["architecture"],
                  code=code,inputs=inputs,methods=NAMES,minutes=CLOCKS,shape=arrays["rna"].shape,
                  input_errors=errors,files={path.name:digest(path) for path in output[:2]})
    with output[-1].open("x") as f:
        print(json.dumps(record,indent=2,allow_nan=False),file=f)
    print("Issued",digest(output[-1]),flush=True)


if __name__=="__main__":
    issue(*map(Path,sys.argv[1:]))
