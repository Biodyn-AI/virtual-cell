"""Form a protected 20-minute HeLa motion forecast from calibrated tracking measurements."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

SITES = ("Reading", "Rotterdam")
RAW = {"Reading": "reading_tracks.csv", "Rotterdam": "DIC-C2DH-HeLa.zip"}


def root_track(k, parents):
    seen = set()
    while parents[k] != 0:
        if k in seen:
            raise ValueError("Cyclic cell lineage")
        seen.add(k)
        k = parents[k]
    return k


def reading(path, late):
    fields = ["cell_line", "repeat", "video", "TID", "time", "well", "family"]
    # Decide permitted rows using only metadata before parsing coordinate values.
    meta = pd.read_csv(path, usecols=fields)
    meta = meta[meta.cell_line.eq("HeLa")].copy()
    step = np.rint(meta.time / 1200).astype(int)
    ok = step.between(0, 39) & ((step % 8 == 7) == late)
    meta = meta[ok].copy()
    meta["step"] = step[ok]
    if (abs(meta.time - 1200 * meta.step) > 120).any():
        raise ValueError("Departures from nominal frame exceed two minutes")
    allowed = set(meta.index)
    v = pd.read_csv(
        path, usecols=["x", "y"], skiprows=lambda n: bool(n) and n - 1 not in allowed
    )
    if len(meta) != len(v):
        raise ValueError("Coordinate projection lost a source row")
    meta[["x", "y"]] = v.to_numpy()
    meta["well"] = meta["repeat"].astype(str) + "/" + meta.well.astype(str)
    meta["movie"] = meta.well + "/" + meta.video.astype(str)
    meta["family"] = meta.movie + "/" + meta.family.astype(str)
    meta["track"] = meta.movie + "/" + meta.TID.astype(str)
    return meta[["movie", "well", "family", "track", "step", "x", "y"]]


def rotterdam(path, late):
    import io
    import tifffile

    rows = []
    with ZipFile(path) as raw:
        for movie in ("01", "02"):
            prefix = f"DIC-C2DH-HeLa/{movie}_GT/TRA/"
            links = [
                list(map(int, l.split()))
                for l in raw.read(prefix + "man_track.txt").decode().splitlines()
                if l.strip()
            ]
            parents = {k: p for k, _, _, p in links}
            for step in range(40):
                if (step % 8 == 7) != late:
                    continue
                with raw.open(prefix + f"man_track{step*2:03d}.tif") as f:
                    image = tifffile.imread(io.BytesIO(f.read()))
                yy, xx = np.nonzero(image)
                labels = image[yy, xx]
                n = np.bincount(labels)
                x = np.bincount(labels, weights=xx)
                y = np.bincount(labels, weights=yy)
                for k in np.flatnonzero(n):
                    if k <= 0:
                        continue
                    rows.append(
                        (
                            movie,
                            movie,
                            movie + "/" + str(root_track(k, parents)),
                            movie + "/" + str(k),
                            step,
                            0.19 * x[k] / n[k],
                            0.19 * y[k] / n[k],
                        )
                    )
    return pd.DataFrame.from_records(
        rows, columns=["movie", "well", "family", "track", "step", "x", "y"]
    )


def histories(df):
    if (df.step % 8 == 7).any() or df.duplicated(["movie", "track", "step"]).any():
        raise ValueError("Hidden future slot or duplicate cell position in input")
    df = df.assign(issue=df.step // 8, slot=df.step % 8)
    records = []
    for keys, g in df.groupby(["issue", "movie", "well", "family", "track"], sort=True):
        if len(g) != 7:
            continue
        pos = g.sort_values("slot")[["x", "y"]].to_numpy()
        if np.isfinite(pos).all():
            records.append((keys, pos))
    if not records:
        raise ValueError("No complete observed history")
    ids = np.array([f"{k[0]}|{k[-1]}" for k, _ in records])
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated forecast ID")
    out = {
        field: np.array([k[i] for k, _ in records])
        for i, field in enumerate(("issue", "movie", "well", "family", "track"))
    }
    return dict(ids=ids, pos=np.stack([pos for _, pos in records]), **out)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project(root, site, truth):
    src = root / "source" / RAW[site]
    if truth:
        from repeat_motion_score import verify_release

        verify_release(root)
    read = reading if site == "Reading" else rotterdam
    frame = read(src, truth)
    if truth:
        if frame.duplicated(["track", "step"]).any():
            raise ValueError("Repeated physical target")
        y = {
            (k, int(step) // 8): (x, y)
            for k, step, x, y in frame[["track", "step", "x", "y"]].itertuples(
                index=False, name=None
            )
        }
        with np.load(root / f"{site}_inputs.npz") as z:
            payload = dict(
                ids=z["ids"],
                target=np.array(
                    [
                        y.get((k, int(t)), (np.nan, np.nan))
                        for k, t in zip(z["track"], z["issue"])
                    ]
                ),
            )
    else:
        payload = histories(frame)
    name = "truth" if truth else "inputs"
    path = root / f"{site}_{name}.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **payload)
    receipt = dict(
        source_sha256=digest(src),
        projected_source_positions=len(frame),
        issued=len(payload["ids"]),
        hidden_slots_projected=bool(truth),
        sha256=digest(path),
    )
    (root / f"{site}_{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(site, name, len(frame), len(payload["ids"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=SITES)
    p.add_argument("stage", choices=["inputs", "truth"])
    a = p.parse_args()
    project(a.root, a.site, a.stage == "truth")
