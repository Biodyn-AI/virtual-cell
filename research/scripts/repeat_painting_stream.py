"""Fit from standard input with no remote storage; seal the exact returned byte streams."""

import argparse
import hashlib
import io
import json
import sys
import tarfile
import numpy as np
from repeat_painting_study import estimate_tables

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donors", type=int, nargs="+", required=True)
    p.add_argument("--sites", type=int, nargs="+", required=True)
    p.add_argument("--nuclear", action="store_true")
    a = p.parse_args()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as reader:
        contents = {
            member.name: reader.extractfile(member).read()
            for member in reader
            if member.name in ("inputs.npz", "frozen_plan.md")
        }
    with np.load(io.BytesIO(contents["inputs.npz"])) as z:
        if a.nuclear:
            from repeat_painting_nuclear_study import tables

            arrays, settings = tables(z, a.sites, a.donors)
        else:
            arrays, settings = estimate_tables(z, a.sites, a.donors)
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    contents["forecasts.npz"] = out.getvalue()
    contents["fit.json"] = (
        json.dumps(settings, indent=2, allow_nan=False) + "\n"
    ).encode()
    seal = {n: hashlib.sha256(blob).hexdigest() for n, blob in contents.items()}
    contents["seal.json"] = (json.dumps(seal, indent=2) + "\n").encode()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as destination:
        for n in ("forecasts.npz", "fit.json", "seal.json"):
            blob = contents[n]
            info = tarfile.TarInfo(n)
            info.size = len(blob)
            destination.addfile(info, io.BytesIO(blob))
