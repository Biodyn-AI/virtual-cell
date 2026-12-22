"""Study 730. Evaluate limiting phosphorylation scenarios without fitting a gain."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

from scripts import systems_glycolytic_bridge as prior
from vhcell import glycolysis_minute_reference_v1 as core
from vhcell import systems_metabolite_context as bath
from vhcell import systems_glycolytic_bridge as b

PLAN = "2923b5bf8cbf5d8d4f565672639dc3a6e2024b524da453d3fa25de3161f86fab"
PINS = {
    "phosphosites": "49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1",
    "site-reference": "5c961def692b63d2417e0cc62c30e1b1750af5f513c118718333c970aeef507c",
    "translation-cell": "8d7eddcb40222aced65be27fbca5a226fa53a02a80e0cc83aca05d34c0be587b",
    "glycolytic-bridge": "853f65f3ed310dff626e31495b7b025b4aff06d54cfe0c4cfa7c1d87b575a0f6",
}
SITES = (("P19367","HK1","S",124,1,("ULK1","ULK2")),
         ("P19367","HK1","S",364,1,("ULK1","ULK2")),
         ("P06744","GPI","S",185,-1,("CSNK2A1",)),
         ("P14618","PKM","Y",148,-1,("EGFR",)),
         ("P14618","PKM","T",365,1,("MAPK8",)))
CASES = tuple("_".join(filter(None,(base,pk))) or "amount"
              for pk in ("","y148","t365") for base in ("","hk","gpi","hk_gpi"))
GRADED = tuple(b.TOLERANCES)
NAMES = ("HK1","GPI","PKM2")


def indices(graph, classes):
    """Require the exact curated records, aligned enzyme classes and intended direction."""
    for key in ("site","operation","enzyme_gene"):
        if not np.array_equal(graph[key], classes[key]):
            raise ValueError(f"Changed enzyme axis {key}")
    ids = []
    for accession,symbol,residue,position,sign,enzymes in SITES:
        hit = np.flatnonzero((graph["accession"]==accession) & (graph["residue"]==residue)
                             & (graph["position"]==position))
        if len(hit)!=1:
            raise ValueError("Missing or repeated canonical site")
        i = hit.item()
        use = (graph["site"]==i) & (graph["enzyme_node"]>=0) & classes["kinase_compatible"]
        writers = graph["genes"][graph["enzyme_gene"][use]]
        if (graph["genes"][graph["substrate_gene"][i]] != symbol
                or graph["site_conflict"][i] or graph["site_activity"][i]!=sign
                or not (graph["operation"][use]==1).all() or sorted(writers)!=list(enzymes)
                or not np.array_equal(writers,graph["nodes"][graph["enzyme_node"][use]])):
            raise ValueError(f"Unverified sign, writer or identity for {symbol} {residue}{position}")
        ids.append(i)
    return ids


def occupancy(log_site):
    p = .5 * np.exp2(log_site)
    if (p.shape!=(len(b.KNOTS),len(SITES)) or np.any(p[0]!=.5)
            or not ((p>0.) & (p<1.)).all() or not np.array_equal(p[:,0],p[:,1])):
        raise ValueError("Invalid occupancy or nonidentical HK1 signals")
    return p


def factors(p, case):
    """Use one HK1 signal, one GPI signal, and at most one PKM2 signal."""
    if case not in CASES:
        raise ValueError("Unregistered activity assumption")
    scale = np.ones((len(p),3))
    if "hk" in case:
        scale[:,0] = 2.*p[:,0]
    if "gpi" in case:
        scale[:,1] = 2.*(1.-p[:,2])
    if "y148" in case:
        scale[:,2] = 2.*(1.-p[:,3])
    if "t365" in case:
        scale[:,2] = 2.*p[:,4]
    return scale


def parameters(log_protein, activity):
    params = b.parameters(log_protein)
    for key, coefficient in zip(("HK1_Vmax","GPI_Vmax","PKM2_Vmax_a","PKM2_Vmax_i"),
                                (*activity,activity[-1]),strict=True):
        params[key] *= float(coefficient)
    return params


def solve(prepared, drive, scale, finite, grade):
    """Use the same temporal boundaries and forward-domain BDF settings as 727."""
    def kinetics(t):
        # The limiting factors are affine in occupancy, so interpolating them is exact.
        return parameters(b.interpolate(drive,t), b.interpolate(scale,t))

    def rhs(t, state):
        return bath.environment(kinetics(t),bath.PHI,0.,(finite,finite))(t,state)

    initial = np.r_[prepared, 0., 0., 0.]
    fun, expand, active = bath.reduce(rhs,initial)

    def jacobian(t, y):
        base = fun(t,y)
        jac = np.zeros((len(y),len(y)))
        for j in range(24):
            upper = y.copy()
            upper[j] += np.sqrt(np.finfo(float).eps)*max(abs(y[j]),1e-7)
            jac[:,j] = (fun(t,upper)-base)/(upper[j]-y[j])
        return jac

    states = [initial]
    rtol,atol = b.TOLERANCES[grade]
    for start,stop in zip(b.KNOTS[:-1],b.KNOTS[1:],strict=True):
        times = np.arange(start+1,stop+1,dtype=float)
        solution = solve_ivp(fun,(start,stop),states[-1][active],method="BDF",jac=jacobian,
                             rtol=rtol,atol=atol,first_step=1e-8,t_eval=times)
        if not solution.success or not np.array_equal(solution.t,times):
            raise ArithmeticError(f"Incomplete integration {start}-{stop} {solution.message}")
        states.extend(expand(y) for y in solution.y.T)
    rates = [list(core.rates(dict(zip(bath.STATES,x[:27].tolist(),strict=True)),kinetics(t)).values())
             for t,x in enumerate(states)]
    return np.stack(states), np.asarray(rates)


def audit(x, rates, drive, scale, finite):
    # Recover the 727 amount-only rates before its independent nominal-rate check.
    activity = np.stack([np.interp(np.arange(len(x)),b.KNOTS,row) for row in scale.T],1)
    amount_only = rates.copy()
    for i,name in enumerate(NAMES):
        amount_only[:,core.RATE_NAMES.index(name)] /= activity[:,i]
    return prior.audit(x,amount_only,drive,finite)


def comparison(pair, base):
    coarse,fine = [prior.ratios(x,y) for x,y in zip(pair,base,strict=True)]
    return prior.describe(fine,coarse)


def bank(folder,name):
    source = folder.parent/(prior.BASE+name)/"issued"
    receipt = "primary.json" if name=="translation-cell" else "issued.json"
    hashes = json.loads(prior.checked(source/receipt,PINS[name]).read_bytes())["files"]
    return lambda filename: prior.checked(source/filename,hashes[filename])


def read(folder):
    with (np.load(bank(folder,"phosphosites")("graph.npz")) as graph,
          np.load(bank(folder,"site-reference")("classes.npz")) as classes,
          np.load(bank(folder,"translation-cell")("coupled.npz")) as cell):
        for key in ("genes","nodes"):
            np.testing.assert_array_equal(cell[key],graph[key])
        ids = indices(dict(graph),classes)
        p = occupancy(cell["site"][:len(b.KNOTS),ids])
        drive = b.inputs(cell["genes"],cell["minutes"],cell["protein"],graph["genes"])
    return drive,p,ids


def check_grade(current,reference):
    (x,v),(y,w) = current,reference
    return dict(states=prior.discrepancy(x,y,1e-10,1e-5),rates=prior.discrepancy(v,w,1e-9,1e-4))


def issue(folder):
    prior.checked(folder/"plan.md",PLAN)
    prior.normal_pressure()
    drive,p,ids = read(folder)
    old = bank(folder,"glycolytic-bridge")
    output = folder/"issued"
    output.mkdir()
    report = dict(study=730,plan=PLAN,code=prior.digest(folder/"frozen.sha256"),pins=PINS,
                  sites=SITES,indices=ids,cases=CASES,checks={},comparisons={},meters={},files={})
    with (output/"drivers.npz").open("xb") as f:
        np.savez_compressed(f,knots=b.KNOTS,occupancy=p,protein=drive,cases=CASES,
                            enzymes=NAMES,symbols=b.SYMBOLS,activity=np.stack([factors(p,c) for c in CASES]))
    report["files"]["drivers.npz"] = prior.digest(output/"drivers.npz")
    for boundary in ("finite","clamped"):
        finite = boundary == "finite"
        refs = {tag:[] for tag in ("coupled","flat")}
        series = {case:[] for case in CASES}
        for grade in GRADED:
            for tag in refs:
                with np.load(old(f"{grade}_{boundary}_{tag}.npz")) as f:
                    if tag=="coupled":
                        np.testing.assert_array_equal(drive,f["drive"])
                    refs[tag].append((np.column_stack([f["states"],f["meters"]]),f["rates"]))
            prepared = refs["coupled"][-1][0][0,:27]
            for case in CASES:
                prior.normal_pressure()
                name = f"{grade}_{boundary}_{case}.npz"
                scale = factors(p,case)
                x,v = solve(prepared,drive,scale,finite,grade)
                with (output/name).open("xb") as f:
                    np.savez_compressed(f,minutes=np.arange(len(x)),states=x[:,:27],meters=x[:,27:],
                                        rates=v,stocks=bath.STATES,meter_names=bath.METERS,reactions=core.RATE_NAMES)
                report["files"][name] = prior.digest(output/name)
                check = dict(invariants=audit(x,v,drive,scale,finite))
                if case=="amount":
                    check["reference"] = check_grade((x,v),refs["coupled"][-1])
                if grade=="fine":
                    check["coarse"] = check_grade((x,v),series[case][0])
                series[case].append((x,v))
                report["checks"][name] = check
                print(name, check.get("coarse",{}),flush=True)

        for case in CASES:
            pair = [y[0] for y in series[case]]
            name = boundary+"_"+case
            base = {tag:[y[0] for y in q] for tag,q in refs.items()}
            if "y148" in case or "t365" in case:
                no_pk = case.rpartition("_")[0] or "amount"
                base["without_pk"] = [y[0] for y in series[no_pk]]
            report["comparisons"][name] = {tag:comparison(pair,q) for tag,q in base.items()}
            meters = pair[-1][-1,27:29]
            ref = base["coupled"][-1][-1,27:29]
            report["meters"][name] = dict(difference=(meters-ref).tolist(),relative=(meters/ref-1.).tolist())
    with (output/"issued.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print("issued",prior.digest(output/"issued.json"))


if __name__=="__main__":
    issue(Path(sys.argv[1]).resolve())
