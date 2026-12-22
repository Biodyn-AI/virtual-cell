"""Reconstruct paired p53 fluorescence histories on the same authors' retrospectively tracked nuclei."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from repeat_p53_irradiation import grid
from repeat_p53_native_field import read_frame
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json

READOUTS=("darmstadt_p45_paired_pixels","darmstadt_p45_paired_table")


def pixel_means(image,positions):
    y,x=np.ogrid[-8:9,-8:9];mask=x*x+y*y<=64
    out=np.full(len(positions),np.nan)
    for i,point in enumerate(positions):
        if not np.isfinite(point).all():continue
        row,col=np.rint(point).astype(int)-1
        if row>=8 and col>=8 and row+8<image.shape[0] and col+8<image.shape[1]:
            out[i]=image[row-8:row+9,col-8:col+9][mask].mean()
    return out


def assignment(native):
    locations=loadmat(native/"fovs4exampleCell.mat",simplify_cells=True)
    b=loadmat(native/"DATA_ALL.mat",variable_names=["b"],simplify_cells=True)["b"]
    # The authors' fig1_.m uses the same zelle index for the coordinates and the b==31|b==32 table.
    inner=np.flatnonzero(locations["x"]==45)
    row=np.flatnonzero(np.isin(b,[31,32]))
    if len(row)!=len(locations["x"]) or len(inner)!=46 or np.any(b[row[inner]]!=32):raise ValueError("Original field mapping differs")
    pos=np.stack([locations["h1"][inner],locations["w1"][inner]],axis=2)
    return row[inner],pos


def project(directory):
    native=directory.parent/"darmstadt"
    ix,locations=assignment(native);ids=np.array([f"original_P45_{n}" for n in ix]);calendar=np.arange(360,1081,15)
    values=loadmat(native/"DATA_ALL.mat",variable_names=["dataOI"],simplify_cells=True)["dataOI"]
    table=values[24:73,ix].T
    pixels=np.full_like(table,np.nan,dtype=float)
    needed={j for target in range(360,1081,40) for j in (target//15,(target+14)//15)}
    for j in sorted(needed):pixels[:,j-24]=pixel_means(read_frame(native,j+1,True),locations[:,j])
    per=[]
    for matrix in (pixels,table):
        z,eligible=grid(matrix,calendar)
        full=np.full((len(ids),19),np.nan);full[eligible]=z
        per.append((full,eligible))
    both=per[0][1]&per[1][1];records={}
    for name,(history,_) in zip(READOUTS,per,strict=True):
        packet=directory/(name+"_early.npz")
        save_npz(packet,dict(ids=ids[both],cell=ids[both],field=np.repeat("P45",both.sum()),early=history[both]))
        records[name]=dict(sha256=digest(packet),rows=len(ids),eligible=int(both.sum()),alignment="paper_clock",
            original_ids=ix[both].tolist(),coordinates=digest(native/"fovs4exampleCell.mat"),frames=digest(native/"p45_earlier_frames.sha256"),
            table=digest(native/"DATA_ALL.mat"),implementation=digest(Path(__file__)))
    save_json(directory/"projections.json",records)
    print("Paired readouts",both.sum(),{k:v["sha256"] for k,v in records.items()},flush=True)


def outcomes(directory):
    seal=json.loads((directory/"issue_restore.json").read_text())
    if not seal["release_sha256"] or seal["issue_manifest"]!=digest(directory/"issue_manifest.json"):raise ValueError("Combined paired banks need cold restoration")
    native=directory.parent/"darmstadt";ix,locations=assignment(native)
    meta=json.loads((directory/"projections.json").read_text());included=np.isin(ix,meta[READOUTS[0]]["original_ids"])
    published=loadmat(native/"DATA_ALL.mat",variable_names=["dataOI"],simplify_cells=True)["dataOI"][80,ix]
    pix=pixel_means(read_frame(native,81,True),locations[:,80])
    return {name:values[included] for name,values in zip(READOUTS,(pix,published),strict=True)}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path);project(cli.parse_args().directory)
