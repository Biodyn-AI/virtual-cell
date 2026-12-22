"""Issue-time projections of the Darmstadt and Harvard radiation studies on the frozen p53 clock."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy.io import loadmat
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def grid(native,clock):
    """Use only the two actual measured brackets within the historical observation window."""
    target=np.arange(360,1081,40)
    step=np.median(np.diff(clock))
    if not np.allclose(np.diff(clock),step) or step<=0 or clock[0]>target[0] or clock[-1]<target[-1]:
        raise ValueError("Invalid native observation calendar")
    high=np.searchsorted(clock,target)
    low=np.maximum(high-1,0)
    exact=np.isclose(clock[high],target)
    low[exact]=high[exact]
    if np.any(clock[high]>1080) or np.any(clock[high]-clock[low]>step+.001):raise ValueError("Noncausal input bracket")
    alpha=(target-clock[low])/np.where(exact,1.,clock[high]-clock[low])
    projected=native[:,low]*(1-alpha)+native[:,high]*alpha
    eligible=np.isfinite(projected).all(axis=1)
    return projected[eligible],eligible


def study_groups(archive):
    storage=archive/"darmstadt"
    with zipfile.ZipFile(storage/"konrath_SingleCellTrajectories.zip") as source:
        if source.testzip() is not None:raise ValueError("Damaged original control archive")
        for member in sorted(source.namelist()):
            if not member.startswith("IR+DMSO_replicateData_repl"):continue
            label=member.split("_repl")[-1].split("_")[0]
            series=np.genfromtxt(io.BytesIO(source.read(member)),skip_header=1,delimiter=",")
            clock=series[:,0]*60;mat=series[:,1:].T
            group=f"darmstadt_konrath_{label}"
            ids=np.array([f"{group}_{idx}" for idx in range(len(mat))])
            # Both plate formats are documented but the deposit does not say which format produced each replicate.
            yield group,"recording_clock",np.repeat(group,len(mat)),ids,mat,clock
    native=loadmat(storage/"DATA_ALL.mat",variable_names=["dataOI","b","exp","xlab"],simplify_cells=True)
    b=native["b"]
    # All three deposited 37C irradiated labels share experiment ID 15 and consequently one experiment weight.
    qualified=np.isin(b,[30,32,38])
    if set(native["exp"][qualified])!={15} or [str(native["xlab"][i-1]) for i in [30,32,38]]!=["63: t37","68: t37","63: t37"]:
        raise ValueError("Darmstadt original condition or experiment identity changed")
    ix=np.flatnonzero(qualified)
    values=native["dataOI"][:,ix].T
    # A full recording copied twice must not acquire double weight. The published original source is sealed.
    seen=set();keep=[]
    for i,row in enumerate(values):
        key=hashlib.sha256(np.ascontiguousarray(row).view("u1")).hexdigest()
        if key not in seen:seen.add(key);keep.append(i)
    ix=ix[keep];values=values[keep]
    group="darmstadt_jentsch_15"
    # The source supplies a condition and experiment vector, with no field identifiers.
    ids=np.array([f"{group}_{i}" for i in ix]);fields=np.repeat(group,len(ix))
    yield group,"paper_clock",fields,ids,values,np.arange(values.shape[1])*15.
    for sample,name,spacing,first in [
        ("july","M20170724_dataMatrices_multipleDoses.mat",15,15),
        ("november","M20171117_2min_dataMatrices_final.mat",2,302),
    ]:
        path=next((archive/"harvard").rglob(name))
        native=loadmat(path,variable_names=["annotation","traces_CFP"],simplify_cells=True)
        a=native["annotation"]
        mask=(a[:,0]=="M20170724_4_10Gy") if sample=="july" else (a[:,0]=="M20171117")
        annotated=a[mask];observations=native["traces_CFP"][mask]
        group="harvard_"+sample
        fields=np.array([f"{group}_field_{int(v)}" for v in annotated[:,1]])
        ids=np.array([f"{field}_{int(cell)}" for field,cell in zip(fields,annotated[:,2],strict=True)])
        if len(set(ids))!=len(ids):raise ValueError("Harvard source identifiers repeat")
        yield group,"paper_clock",fields,ids,observations,first+np.arange(observations.shape[1])*spacing


def project(archive):
    dest=archive/"irradiation";dest.mkdir(exist_ok=True)
    roster={}
    for group, alignment, fields,ids,mat,clock in study_groups(archive):
        z,eligible=grid(mat,clock)
        at=np.flatnonzero(np.isclose(clock,1200))
        if len(at)!=1:raise ValueError(f"{group} has no unique native 20-hour reading")
        p=dest/(group+"_early.npz")
        save_npz(p,dict(early=z,ids=ids[eligible],cell=ids[eligible],field=fields[eligible]))
        roster[group]=dict(alignment=alignment,source_rows=len(ids),eligible=int(eligible.sum()),
                 fields=int(len(set(fields))),native_start=float(clock[0]),native_period=float(clock[1]-clock[0]),
                 target_native_index=int(at[0]),target_minutes=float(clock[at[0]]),sha256=digest(p))
    save_json(dest/"projections.json",roster)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("archive",type=Path)
    project(cli.parse_args().archive)
