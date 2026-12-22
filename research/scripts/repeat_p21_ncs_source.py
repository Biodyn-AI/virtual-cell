"""Project matched upstream and receiving p21 measurements without decoding later optical values."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np
from scipy.io import loadmat
from repeat_p53_nutlin_source import children, element, matrix, native_variable, numeric_at
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

HARVARD = {"december2018": "M20181214_cellCycle_dataMatrix_final.mat",
           "december2017": "M20171211_binucleated_dataMatrix_final.mat"}
CLOCKS = np.arange(0, 541, 30)
DATES = ("p21Cdk2_MCF7_NCSRepeated_", "20230623_MCF7_NCS_p21Cdk2_", "20230625_MCF7_p21Cdk2_NCSRepeated_")
DOSE = {"harvard": 500, "minnesota": 400}


def scalar(payload):
    kind, shape, _, pos = matrix(payload)
    tag, values, _ = element(payload, pos)
    if kind == 4:
        return bytes(values).decode({16:"utf8", 17:"utf-16le", 4:"utf-16le", 2:"latin1"}[tag]).strip("\0")
    if np.prod(shape) != 1:
        raise ValueError("A native cell identifier must be scalar")
    return str(int(np.frombuffer(values, {1:"i1", 2:"u1", 3:"<i2", 4:"<u2", 5:"<i4", 6:"<u4", 7:"<f4", 9:"<f8", 12:"<i8", 13:"<u8"}[tag])[0]))


def minnesota_panel(blob, minutes):
    if np.any(minutes % 10) or blob[126:128] != b"IM" or struct.unpack_from("<I", blob, 128)[0] != 15:
        raise ValueError("Expected complete ten-minute MATLAB-5 source")
    _, mat, _ = element(memoryview(zlib.decompress(blob[136:])), 0)
    kind, shape, name, pos = matrix(mat)
    if (kind, shape, name) != (2, (1, 1), "measurements_samplepts"):
        raise ValueError("Unexpected measurement structure")
    _, width, pos = element(mat, pos)
    _, names, pos = element(mat, pos)
    width = int.from_bytes(width, "little")
    fields = {}
    for i in range(0, len(names), width):
        label = bytes(names[i:i+width]).strip(b"\0").decode()
        _, data, pos = element(mat, pos)
        if label in ("singleCellTraces", "cellAnnotation"):
            fields[label] = data
    annotations, members = children(fields["cellAnnotation"])
    if annotations[1] != 3:
        raise ValueError("Expected preparation, original field, and cell ID")
    days, positions, individual = np.asarray([scalar(p) for p in members]).reshape(annotations, order="F").T
    if len(set(days)) != 1:
        raise ValueError("One original field unexpectedly contains multiple preparations")
    labeled = np.array([a+"pos"+b for a,b in zip(days, positions, strict=True)])
    ids = np.array([a+"_cell"+b for a,b in zip(labeled, individual, strict=True)])
    rows, frames = np.broadcast_arrays(np.arange(len(ids))[:, None], minutes[None, :]//10)
    fluorescence = numeric_at(fields["singleCellTraces"], (rows, frames))
    return ids, labeled, ids, days[0], fluorescence


def harvard_panel(root, name, channel, minutes):
    path = root / "harvard/MS2_analysis_scripts_20200603" / HARVARD[name]
    tree = json.loads((root / "harvard_tree.json").read_text())
    published = next(k for k in tree["tree"] if k["path"].endswith("/"+path.name))
    blob = path.read_bytes()
    if hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest() != published["sha"]:
        raise ValueError("Original Harvard Git object differs")
    annotations = loadmat(path, variable_names=["annotation"], simplify_cells=True)["annotation"]
    if name == "december2018":
        origin, interval = 96, 15
        fields = np.array([f"{s}_pos{pos}" for s,pos,_ in annotations])
        cells = np.array([f"{field}_cell{individual}" for field,individual in zip(fields, annotations[:,2], strict=True)])
        ids = cells
    else:
        origin, interval = 0, 5
        fields = annotations[:,0].astype(str)
        cells = np.array([f"{s}_cell{individual}" for s,individual,_ in annotations])
        ids = np.array([f"{c}_nucleus{n}" for c,n in zip(cells, annotations[:,2], strict=True)])
    if len(set(ids)) != len(ids) or np.any(minutes % interval):
        raise ValueError("Ambiguous native Harvard cell clock")
    rows, frames = np.broadcast_arrays(np.arange(len(ids))[:,None], origin+minutes[None,:]//interval)
    return ids, fields, cells, name, numeric_at(native_variable(path, channel), (rows, frames))


def donor_mean(field, cells, values, exclude=None):
    distinct = [g for g in np.unique(field) if g != exclude]
    if not distinct:
        raise ValueError("No independent upstream source remains")
    return np.mean([np.mean([values[(field==g)&(cells==c)].mean(axis=0) for c in np.unique(cells[field==g])],axis=0)
                    for g in distinct],axis=0)


def upstream(sources, negative_marks_missing):
    keys = (0,1,2,4)
    joint = [np.concatenate([s[k] for s in sources]) for k in keys]
    seen = np.isfinite(joint[3]).all(axis=1)
    if negative_marks_missing:
        seen &= (joint[3] >= 0).all(axis=1)
    if set(joint[1]) != set(joint[1][seen]):
        raise ValueError("One upstream acquisition has no complete historical tracks")
    return [v[seen] for v in joint]


def minnesota_sources(root, kind, minutes):
    folder = root / "sources_followup/p21"
    source = folder / "xrc7k83tjv.zip"
    receipt = json.loads((folder/"xrc7k83tjv_source.json").read_text())
    if receipt["sha256"] != digest(source):
        raise ValueError("Minnesota source archive changed")
    prefix = "p21 Imaging Data/NCS0h_" if kind == "p21" else "Imaging Data/NCS_0h_"
    with zipfile.ZipFile(source) as bundle:
        for path in sorted(receipt["files"]):
            if prefix not in path:
                continue
            blob = bundle.read(path)
            if hashlib.sha256(blob).hexdigest() != receipt["files"][path]:
                raise ValueError(path)
            yield minnesota_panel(blob, minutes)


def receivers(root, minutes):
    for date in HARVARD:
        yield "harvard_"+date, [harvard_panel(root, date, "traces_Texas", minutes)]
    grouped = {d:[] for d in DATES}
    for panel in minnesota_sources(root, "p21", minutes):
        grouped[panel[3]].append(panel)
    if [len(grouped[d]) for d in DATES] != [2,3,3]:
        raise ValueError("Expected three physical single-dose preparations with eight total fields")
    for group, day in zip(("undated","june23","june25"), DATES, strict=True):
        yield "minnesota_"+group, grouped[day]


def project(root):
    folder = root / "p21_ncs"
    upstream_sources = {"harvard": upstream([harvard_panel(root, "december2017", "traces_CFP", CLOCKS)], False),
                        "minnesota": upstream(list(minnesota_sources(root, "p53", CLOCKS)), True)}
    catalog = {}
    for group, panels in receivers(root, CLOCKS):
        ids, fields, cells, values = (np.concatenate([p[k] for p in panels]) for k in (0,1,2,4))
        site = group.split("_")[0]
        seen = np.isfinite(values).all(axis=1)
        if site == "minnesota":
            seen &= (values >= 0).all(axis=1)
        if len(set(ids)) != len(ids) or set(fields[seen]) != set(fields):
            raise ValueError(group+" contains unidentified or unsupported fields")
        donor_ids, donor_fields, donor_cells, donors = upstream_sources[site]
        driver = np.empty_like(values[seen])
        for f in np.unique(fields[seen]):
            exclude = f if group=="harvard_december2017" else None
            driver[fields[seen]==f] = donor_mean(donor_fields, donor_cells, donors, exclude)
        path = folder / (group+"_early.npz")
        save_npz(path, dict(ids=ids[seen], field=fields[seen], cell=cells[seen], early=values[seen], upstream=driver))
        catalog[group] = dict(packet=digest(path), deposited=len(ids), eligible=int(seen.sum()), cells=len(set(cells[seen])),
             prepared=panels[0][3], dose_ng_ml=DOSE[site], donor_nuclei=len(donor_ids), donor_fields=np.unique(donor_fields).tolist(),
             receiving_fields={f:dict(deposited=int(sum(fields==f)),eligible=int(sum((fields==f)&seen))) for f in np.unique(fields)})
    save_json(folder/"earlier.json", dict(groups=catalog,clocks_min=CLOCKS.tolist(),target_min=630,
        plan=digest(folder/"registration.md"),original_archive=digest(root/"sources_followup/p21/xrc7k83tjv.zip")))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("root",type=Path)
    project(cli.parse_args().root)
