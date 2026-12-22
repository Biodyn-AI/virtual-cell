"""Synthetic Oxford and Cambridge H5AD archives with no participant data."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repeat_surface_transfer_reader_audit as reader


def synthetic(root, site, monkeypatch):
    rng = np.random.default_rng(42)
    cam = site == "Cambridge"
    # B and A tie on positive rows. The larger C loses because its excess rows
    # have proteins measured only in hidden channels. D supplies too few rows.
    sample = np.repeat(["P_B", "P_A", "P_C", "P_D", "P_E", "P_F", "P_G"],
                       [900, 900, 905, 895, 920, 930, 920])
    n = len(sample)
    person = np.where(sample=="P_D", "two", "one")
    values = rng.integers(0, 3, size=(n, 27))
    values[:,0] = 4
    values[np.flatnonzero(sample=="P_C")[:12],:20] = 0
    values[3] = 0
    values[903] = 0
    ids = np.array([f"cell-{i}" for i in rng.permutation(n)])
    if cam:
        fields = dict(Site=np.where(sample=="P_E", "Ncl", site),
                      Resample=np.where(sample=="P_F", "Resample", "Initial"),
                      time_after_LPS=np.where(sample=="P_G", "10h", "nan"),
                      patient_id=person, sample_id=sample)
    else:
        fields = dict(Institute=np.where(np.isin(sample, ["P_E","P_F","P_G"]), "St_Georges", site),
                      COMBAT_ID=person, scRNASeq_sample_ID=sample, Pool_ID=np.repeat("P", n))
    features = ["AB_fake"+str(k) for k in range(192)]
    markers = ("CD3 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT CD226 CD279 CD103 CD107a "
               "CD155 CD275 CD154 ICOS CCR6 CXCR5 CD1c CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR").split()
    slots = [16,45,37,69,38,62,80,132,40,120,39,61,70,8,4,14,83,59,60,73,33,17,35,19,18,28,72]
    for j, k in enumerate(slots):
        features[k] = "AB_"+markers[j]
    features[80] = "AB_B3GAT1" if cam else "AB_CD57Recombinant"
    monkeypatch.setitem(reader.PANELS, site, hashlib.sha256("\n".join(features).encode()).hexdigest())
    monkeypatch.setattr(reader, "BLOCK", 10003)
    for folder in ("sources","calibration","outcomes"):
        (root/folder).mkdir(exist_ok=True)
    path = root/"sources"/("haniffa.h5ad" if cam else "oxford.h5ad")
    with h5py.File(path, "w") as store:
        obs, var = store.create_group("obs"), store.create_group("var")
        key = "covid_index" if cam else "_index"
        obs.attrs["_index"] = key
        obs[key] = ids.astype("S")
        for field, column in fields.items():
            categories, codes = np.unique(column, return_inverse=True)
            if field == "time_after_LPS":
                codes[(column=="nan") & (np.arange(n)%2==0)] = -1
            obs[field] = codes
            obs["__categories/"+field] = categories.astype("S")
        var["_index"] = np.array(["AB_CD4"]+features, dtype="S")
        var["feature_types"] = np.r_[0, np.ones(192, dtype=int)]
        var["__categories/feature_types"] = np.array(["Gene Expression", "Antibody Capture"], dtype="S")
        raw = store.create_group("layers/raw")
        raw.attrs["shape"] = [n,193]
        # Include unsorted coordinates, empty rows and split the CD3 counts in two.
        rows, col = np.nonzero(np.column_stack((values[:,0], values[:,0], values[:,1:])))
        raw["indices"] = np.array([17, 17]+[k+1 for k in slots[1:]])[col]
        raw["indptr"] = np.r_[0,np.bincount(rows, minlength=n).cumsum()]
        raw["data"] = np.where(col<2, 2, values[rows,np.maximum(col-1,0)]).astype("float32")
    token = site+"-"+hashlib.sha256(f"{site}/one".encode()).hexdigest()[:16]
    candidate = np.flatnonzero((sample=="P_A") & (values[:,:20].sum(1)>0))
    ranked = sorted(candidate, key=lambda i: hashlib.sha256(
        f"surface-v1/{site}/one/P_A/{ids[i]}".encode()).digest())
    ref, query = ranked[:128], ranked[128:896]
    np.savez(root/"calibration"/f"{token}.npz", ids=ids[query], reference_ids=ids[ref],
             x=values[ref,:20], query=values[query,:20], y=values[ref,20:])
    np.savez(root/"outcomes"/f"{token}.npz", ids=ids[query], y=values[query,20:])
    donor = dict(count=900, pool="P", sample_sha256=hashlib.sha256(b"P_A").hexdigest())
    meta = dict(site=site, archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                initial=2, excluded=1, donors={token:donor},
                mapping=dict(zip(markers, (features[k] for k in slots))))
    (root/f"{site}.json").write_text(json.dumps(meta))
    return token


@pytest.mark.parametrize("site", ["Oxford", "Cambridge"])
def test_rebuilds_cohort_winner_and_detects_altered_count(tmp_path, site, monkeypatch):
    name = synthetic(tmp_path, site, monkeypatch)
    verified = reader.audit_site(tmp_path, site)
    assert verified["participants"] == 1
    assert verified["donors"][name]["eligible_cells"] == 899
    assert verified["query_target_counts"] == 768*7
    file = tmp_path/"outcomes"/f"{name}.npz"
    with np.load(file) as saved:
        packet = dict(saved)
    packet["y"][0,0] += 1
    np.savez(file, **packet)
    with pytest.raises(AssertionError):
        reader.audit_site(tmp_path, site)


def test_sample_hash_and_extra_files_are_checked(tmp_path, monkeypatch):
    name = synthetic(tmp_path, "Oxford", monkeypatch)
    path = tmp_path/"Oxford.json"
    meta = json.loads(path.read_text())
    extra = tmp_path/"calibration"/"Oxford-extra.npz"
    np.savez(extra, ids=[1])
    with pytest.raises(ValueError, match="inventory"):
        reader.audit_site(tmp_path, "Oxford")
    extra.unlink()
    meta["donors"][name]["sample_sha256"] = "altered"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata"):
        reader.audit_site(tmp_path, "Oxford")


def test_both_cohorts_and_reference_order(tmp_path, monkeypatch):
    synthetic(tmp_path, "Oxford", monkeypatch)
    name = synthetic(tmp_path, "Cambridge", monkeypatch)
    manifest = b"synthetic release"
    (tmp_path/"issued.sha256").write_bytes(manifest)
    (tmp_path/"issued.json").write_text(json.dumps({"release":hashlib.sha256(manifest).hexdigest()}))
    report = reader.audit(tmp_path)
    assert set(report["sites"]) == {"Oxford", "Cambridge"}
    assert report["sites"]["Cambridge"]["specimens"] == 4
    assert json.loads(json.dumps(report)) == report
    path = tmp_path/"calibration"/f"{name}.npz"
    with np.load(path) as old:
        packet = dict(old)
    packet["reference_ids"] = packet["reference_ids"][::-1]
    np.savez(path, **packet)
    with pytest.raises(AssertionError, match="reference_ids"):
        reader.audit(tmp_path)


def test_marker_order_and_raw_checksum(tmp_path, monkeypatch):
    synthetic(tmp_path, "Cambridge", monkeypatch)
    monkeypatch.setitem(reader.PANELS, "Cambridge", "changed")
    with pytest.raises(ValueError, match="antibody"):
        reader.audit_site(tmp_path, "Cambridge")
    with (tmp_path/"sources"/"haniffa.h5ad").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="archive"):
        reader.audit_site(tmp_path, "Cambridge")


def test_prevents_early_opening(tmp_path):
    with pytest.raises(FileNotFoundError, match="issued"):
        reader.audit(tmp_path)
    (tmp_path/"issued.json").write_text('{"release":"bad"}')
    (tmp_path/"issued.sha256").write_text('tampered')
    with pytest.raises(ValueError, match="manifest"):
        reader.audit(tmp_path)
