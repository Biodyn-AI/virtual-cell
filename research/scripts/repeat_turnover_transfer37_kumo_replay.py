"""Complete original Nagoya Kumo forecasts one certified public-model query chunk at a time."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def physical_call(x, y, q, engine):
    sha = hashlib.sha256(engine.encode())
    for matrix in (x, y, q):
        contiguous = np.ascontiguousarray(matrix)
        sha.update(repr((contiguous.dtype.str, contiguous.shape)).encode("ascii"))
        sha.update(memoryview(contiguous).cast("B"))
    return sha.hexdigest()


class ChunkSaved(Exception):
    """Stop the official issuer after a new chunk without publishing a partial bank."""


def advance(study, stage, cache, all_calls=False):
    from kumo_direct_no_cache import predict
    from repeat_kumo_regression import CHECKPOINTS
    features = study/"models/nagoya_features.npz"
    capture = json.loads((stage/"packet.json").read_text())
    size = capture["size"]
    if size not in ("small", "medium", "large") or digest(stage/"packet.npz") != capture["packet"]:
        raise ValueError("Unexpected checkpoint size or captured packet")
    engine = "kumo_" + size
    certificate = stage/"direct_parity"/(size+".json")
    proof = json.loads(certificate.read_text())
    original = study/"repro/repeat_turnover_multichemistry_fit.py"
    adapters = stage.parents[1]
    if (digest(features)!=capture["source_features"] or digest(original)!=capture["original_issuer"]
        or not proof["proof"]["passed"] or proof["bank"]!=digest(certificate.with_suffix(".npz"))
        or proof["checkpoint"]!=CHECKPOINTS[size] or proof["backend"]!=digest(stage/"kumo_direct_no_cache.py")
        or proof["base_adapter"]!=digest(adapters/"kumo_neural_metal.py")
        or proof["windowed_adapter"]!=digest(adapters/"kumo_windowed_metal.py")
        or proof["lowmemory_adapter"]!=digest(adapters/"kumo_lowmemory_metal.py")):
        raise ValueError("Frozen protein study or public model verification changed")
    if (study/"release.json").exists():
        raise ValueError("Study has already opened")
    code = importlib.util.spec_from_file_location("frozen_nagoya_public_issuer",original)
    issuer = importlib.util.module_from_spec(code)
    code.loader.exec_module(issuer)
    work = stage/"original_replay"
    (work/"models").mkdir(exist_ok=True,parents=True)
    physical = work/"models/nagoya_features.npz"
    if not physical.exists():
        os.link(features,physical)
    if digest(physical)!=capture["source_features"]:
        raise ValueError("Different scientific input in staging")
    bank_path = work/"models"/("nagoya_"+engine+".npz")
    repo_output = study/"models"/("nagoya_"+engine+".npz")
    if repo_output.exists():
        if not (work/"completed.json").exists() or digest(repo_output)!=json.loads((work/"completed.json").read_text())["output"]:
            raise ValueError("Another original protein bank already exists")
        return True
    with np.load(stage/"packet.npz",allow_pickle=False) as z:
        first_key = physical_call(z["train_x"],z["train_y"],z["query_x"],engine)
        first_ids = z["query_ids"]
    direct = stage/"full_direct.npz"
    if not all_calls:
        direct_receipt = json.loads((stage/"full_direct.json").read_text())
        if (direct_receipt["output"]!=digest(direct) or direct_receipt["packet"]!=capture["packet"]
            or direct_receipt["parity"]!=digest(certificate)):
            raise ValueError("Restored completed full/direct call required")
    calls = []
    def replay(x, y, q, task, _weights):
        if task!=engine:
            raise ValueError("Unexpected original engine")
        key = physical_call(x,y,q,task)
        calls.append(key)
        if not all_calls and key == first_key:
            with np.load(direct,allow_pickle=False) as z:
                if not np.array_equal(z["ids"],first_ids):
                    raise ValueError("Restored full/direct query order differs")
                return {k:z[k] for k in ("median","quantile_average")}
        folder = work/key
        folder.mkdir(exist_ok=True)
        parts = []
        for offset in range(0,len(q),256):
            output = folder/f"{offset:05d}.npz"
            receipt = output.with_suffix(".json")
            if receipt.exists():
                recorded = json.loads(receipt.read_text())
                if (recorded["output"]!=digest(output) or recorded["call"]!=key
                    or recorded["parity"]!=digest(certificate) or recorded["offset"]!=offset):
                    raise ValueError("A prior partial original prediction changed")
                with np.load(output,allow_pickle=False) as z:
                    parts.append({k:z[k] for k in ("median","quantile_average")})
            else:
                predicted = predict(x,y,q[offset:offset+256],cache,size)
                if not all(v.shape==(min(256,len(q)-offset),) and np.isfinite(v).all() for v in predicted.values()):
                    raise ValueError("Unexpected original functional or physical row count")
                save_npz(output,predicted)
                save_json(receipt,dict(output=digest(output),call=key,offset=offset,parity=digest(certificate)))
                print(f"Recorded {key[:12]} rows {offset} to {min(len(q),offset+256)}",flush=True)
                raise ChunkSaved
        return {k:np.concatenate([part[k] for part in parts]) for k in ("median","quantile_average")}
    with open("/tmp/vcell-metal-kumo.lock","a") as lock, patch.object(issuer,"public",replay):
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            issuer.issue(work,"nagoya",engine,None)
        except ChunkSaved:
            return False
    expected=9 if size=="large" else 6
    if len(calls)!=expected or len(set(calls))!=expected or calls[0]!=first_key:
        raise ValueError("Original control arm did not request every receiving and calibration design")
    with np.load(bank_path,allow_pickle=False) as z:
        if not np.array_equal(z["ids"],first_ids) or z["values"].shape!=(len(first_ids),12):
            raise ValueError("Original issuer returned an incomplete canonical bank")
        if size=="large":
            # The frozen Large stack additionally consumes genuine predictions on three disjoint calibration folds.
            tagdir=stage/"fold_inputs"
            contracts=json.loads((tagdir/"contracts.json").read_text())["contracts"]
            if [r["call"] for r in contracts]!=calls:raise ValueError("Original Large training or query roster changed")
            reconstructed={}
            for record in contracts[6:]:
                packet=tagdir/(record["tag"]+".npz")
                if digest(packet)!=record["packet"]:raise ValueError("Changed original calibration fold")
                with np.load(packet) as fold:fold_ids=fold["ids"]
                halves=[]
                for offset in range(0,len(fold_ids),256):
                    with np.load(work/record["call"]/f"{offset:05d}.npz") as part:halves.append(part["median"])
                for protein,v in zip(fold_ids,np.clip(np.concatenate(halves),0,1),strict=True):
                    if protein in reconstructed:raise ValueError("Protein repeated across calibration folds")
                    reconstructed[protein]=v
            np.testing.assert_array_equal(z["oof"],[reconstructed[k] for k in z["train_ids"]])
    # Publish only the validated full output of the unchanged original issuer.
    save_json(work/"completed.json",dict(output=digest(bank_path),original_issuer=digest(original),
              checkpoint=proof["checkpoint"],parity=digest(certificate),calls=calls,frontend=digest(Path(__file__))))
    os.link(bank_path,repo_output)
    return True


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("stage",type=Path)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--all-calls", action="store_true", help="Issue the original full/direct call in the same resumable stream")
    args=cli.parse_args()
    advance(args.study,args.stage,args.cache,args.all_calls)
