"""Issue fixed alternative starting-value comparisons for two-clock human RNA forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SITES = ("Kyoto", "Bethesda", "Vienna_deeper", "Vienna")
WEIGHT_SHA = "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb"


def starting_values(features, kind):
    recent = features[:, 1]
    if kind == "carry":
        return recent
    if kind == "ordinary":
        # The third registered column is the observed log(recent/initial), before shrinkage.
        np.testing.assert_allclose(features[:, 2], np.log(recent / features[:, 0]), atol=1e-14)
        return np.clip(recent * np.exp(features[:, 2]), 0, 1)
    raise ValueError(f"Unknown starting value {kind}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_data(folder, backup):
    from create_recovery import signer_fingerprint, verify_signed_receipt

    receipt = json.loads((folder / "recovery.json").read_text())
    snapshot = Path(receipt["snapshot"])
    verify_signed_receipt(snapshot, signer_fingerprint(backup / "signing/recovery_ed25519.pub"))
    saved = snapshot / "data"
    assert digest(saved / "release.sha256") == receipt["release"]
    return saved, receipt["release"]


def issue(analyses, site):
    from repeat_turnover_fibroblast134 import protect
    from repeat_turnover_sparse_predict import public

    backup = analyses.parent / "backups/2026-12-06-repeat-study"
    pretrained, p_release = verified_data(analyses / "2026-12-14-rna-sequence-pretrained" / site, backup)
    sequence, s_release = verified_data(analyses / "2026-12-14-rna-sequence-clock" / site, backup)
    dest = analyses / "2026-12-14-rna-alternative-offsets" / site
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "recovery.json").exists():
        verified_data(dest, backup)
        return
    weight = analyses / "2026-12-07-repeat-tabdpt-gpu/post_reboot/public_cache/tabdpt1_3.safetensors"
    assert digest(weight) == WEIGHT_SHA
    files = {"issue.py": Path(__file__), "design.md": dest.parent / "design.md"}
    blocks = []
    for fold in (0, 1):
        p = pretrained / f"context_{fold}.npz"
        manifest = json.loads((pretrained / "contexts.json").read_text())
        assert digest(p) == manifest["folds"][str(fold)]["expanded"]
        files["inputs/" + p.name] = p
        columns = {}
        with np.load(p) as context:
            x, q, y = context["x"], context["q"], context["y"]
            assert x.shape == (1024, 16) and q.shape == (len(context["ids"]), 16)
            np.testing.assert_allclose(x[:,1]*np.exp(1.5*np.minimum(x[:,5], 0)), context["train_anchor"], atol=1e-14)
            np.testing.assert_allclose(q[:,1]*np.exp(1.5*np.minimum(q[:,5], 0)), context["anchor"], atol=1e-14)
            for anchor in ("carry", "ordinary"):
                partial = dest / f"{anchor}_{fold}.npz"
                salt = digest(p)
                if not partial.exists():
                    train_start = starting_values(x, anchor)
                    query_start = starting_values(q, anchor)
                    target = y - train_start
                    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x, target).predict(q)
                    tabdpt = public(x, target, q, "tabdpt", weight)
                    names = ("ridge", "tabdpt_mean", "tabdpt_median")
                    raw = np.column_stack((ridge, tabdpt["mean"], tabdpt["median"]))
                    output = np.clip(raw + query_start[:,None], 0, 1)
                    assert np.isfinite(output).all()
                    np.savez_compressed(partial, genes=context["ids"], names=names, raw=raw, start=query_start,
                                        train_start=train_start, values=output, original_context=salt)
                with np.load(partial) as estimates:
                    assert estimates["original_context"].item() == salt
                    np.testing.assert_equal(estimates["genes"], context["ids"])
                    np.testing.assert_equal(estimates["train_start"], starting_values(x, anchor))
                    np.testing.assert_equal(estimates["start"], starting_values(q, anchor))
                    np.testing.assert_equal(estimates["values"], np.clip(estimates["raw"]+estimates["start"][:, None],0,1))
                    for j, k in enumerate(estimates["names"]):
                        columns[k+"/"+anchor] = estimates["values"][:,j]
                files[partial.name] = partial
                print(site, fold, anchor, flush=True)
            blocks.append((context["ids"], context["available"], columns))
    ids = np.concatenate([r[0] for r in blocks])
    order = np.argsort(ids)
    ids = ids[order]
    available = np.concatenate([r[1] for r in blocks])[order]
    columns = {n: np.concatenate([r[2][n] for r in blocks])[order] for n in blocks[0][2]}
    with np.load(sequence / "issued.npz") as reference, np.load(pretrained / "issued.npz") as public_ref:
        for bank in (reference, public_ref):
            np.testing.assert_equal(bank["genes"], ids)
            np.testing.assert_equal(bank["available"], available)
        for old, anchor in (("direct","direct"), ("residual","physical")):
            columns["ridge/"+anchor] = reference["values"][:,reference["names"].tolist().index("saluki/ridge/"+old)]
            for summary in ("mean","median"):
                name = "saluki/tabdpt/"+old+"/"+summary
                columns["tabdpt_"+summary+"/"+anchor] = public_ref["values"][:,public_ref["names"].tolist().index(name)]
    names = sorted(columns)
    assert len(names) == 12 and len(set(ids)) == len(ids)
    bank = dest/"issued.npz"
    np.savez_compressed(bank, genes=ids, available=available, names=names, values=np.column_stack([columns[n] for n in names]))
    files[bank.name] = bank
    info = dict(site=site, genes=len(ids), methods=names, bank=digest(bank), weights=WEIGHT_SHA,
                primary="previously signed direct and physical columns copied without modification",
                retrospective=True, outcomes_read_by_issuer=0, source_releases=[s_release,p_release])
    receipt = dest/"numerical.json"
    receipt.write_text(json.dumps(info,indent=2)+"\n")
    files[receipt.name] = receipt
    release = protect(dest, backup, "rna_alternative_offsets_"+site, files)
    (dest/"recovery.json").write_text(json.dumps(release,indent=2)+"\n")
    print(site,release["release"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analyses", type=Path)
    args = parser.parse_args()
    analyses = args.analyses
    source = analyses / "2026-12-07-repeat-tabdpt-gpu/post_reboot/f41_balanced/qualification/source"
    sys.path[:0] = [str(Path(__file__).parent),str(analyses.parent/"backups/2026-12-06-repeat-study"),
                    str(source),str(analyses/"2026-12-07-repeat-matrix/analog/tabdpt/runtime")]
    os.environ.update(HF_HUB_OFFLINE="1",KMP_DUPLICATE_LIB_OK="TRUE")
    for site in SITES:
        issue(analyses,site)


if __name__ == "__main__":
    main()
