"""Form a common-chemical drug replication panel from previously unscored destination families."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_drug_data import (
    SOURCES,
    PREFIX,
    RECIPIENTS,
    FIELDS,
    exact_drugs,
    hash_number,
    release,
    allowed_values,
    matrix,
    write_json,
)


def prepare(root, folder):
    original = folder.parent
    ids, chem = release(original)
    registry = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    ).set_index("ModelID")
    registry = registry[
        registry.PatientID.ne("")
        & registry.OncotreeLineage.ne("")
        & registry.ModelType.eq("Cell Line")
    ]
    old = {}
    for s in RECIPIENTS:
        with np.load(original / f"{s}_inputs.npz") as f:
            old[s] = dict(f)
    common = sorted(
        set(old["CCLE"]["drug_ids"])
        & set(old["gCSI"]["drug_ids"])
        & exact_drugs(chem, *RECIPIENTS)
    )
    if len(common) != 6:
        raise ValueError(f"Unexpected strict common-chemical roster {common}")
    lines = {}
    hs = {}
    qset = {}
    source_ids = {}
    for s, other in (("CCLE", "gCSI"), ("gCSI", "CCLE")):
        trained = old[s]["models"][old[s]["training"]].tolist()
        held_other = dict(
            zip(
                old[other]["families"][~old[other]["training"]],
                old[other]["models"][~old[other]["training"]],
            )
        )
        present = set(ids.loc[ids.source.eq(s), "improve_sample_id"])
        q = [c for c in held_other.values() if c in present and c in registry.index]
        prior = set(old[s]["families"])
        if set(registry.loc[q].PatientID) & prior:
            raise ValueError("A receiving family previously appeared in this study")
        lines[s] = trained + q
        hs[s] = set(trained)
        qset[s] = set(q)
        source_ids[s] = {site: exact_drugs(chem, s, PREFIX[site]) for site in SOURCES}
    if set(registry.loc[list(qset["CCLE"])].PatientID) & set(
        registry.loc[list(qset["gCSI"])].PatientID
    ):
        raise ValueError("Receiving families overlap across the reserve panels")
    target_raw = allowed_values(
        original,
        lambda s, c, d: (
            ("auc",) if s in RECIPIENTS and c in hs[s] and d in common else ()
        ),
    )
    train_y = {
        s: matrix(target_raw[target_raw.source.eq(s)], sorted(hs[s]), common, "auc")
        for s in RECIPIENTS
    }
    importance = {
        s: np.diff(np.nanquantile(y, [0.2, 0.8], axis=0), axis=0)[0]
        * np.isfinite(y).mean(0)
        for s, y in train_y.items()
    }
    norm = lambda x: (x - np.nanmedian(x, axis=0)) / np.maximum(
        np.nanstd(x, axis=0), 0.01
    )
    correlation = np.mean(
        [abs(np.corrcoef(np.nan_to_num(norm(y)).T)) for y in train_y.values()], axis=0
    )
    value = np.mean(
        [v / np.maximum(v.mean(), 0.001) for v in importance.values()], axis=0
    )
    first = np.argmax(value)
    value *= np.maximum(0.05, 1 - correlation[:, first])
    value[first] = -1
    pilots = np.array([first, np.argmax(value)])
    pnames = {common[i] for i in pilots}
    union = set().union(*map(set, lines.values()))

    def permitted(s, c, d):
        if s in RECIPIENTS and c in qset[s] and d in pnames:
            return ("auc",)
        if s in SOURCES and c in registry.index:
            return FIELDS if c in union and d in common else ("auc",)
        return ()

    raw = allowed_values(original, permitted)
    ref = (
        registry.loc[
            registry.index.intersection(
                pd.unique(raw.loc[raw.source.isin(SOURCES), "cell"])
            )
        ]
        .sort_index()
        .drop_duplicates("PatientID")
    )
    ref = ref[
        ref.PatientID.map(
            lambda p: hash_number("virtual-cell-repeat-drug-role", p) % 100 < 55
        )
    ]
    # A probe drug identity must have one stable canonical structure within each source; distinct
    # structures sharing a harmonized token are retained only in matching source channels.
    features = sorted(pd.unique(raw.loc[raw.source.isin(SOURCES), "drug"]))
    src = {s: raw[raw.source.eq(s)] for s in SOURCES}
    accepted = {}
    for site in SOURCES:
        subset = chem[chem.DrugID.str.startswith(PREFIX[site] + ".")]
        accepted[site] = set(
            subset.groupby("improve_chem_id")
            .canSMILES.nunique()
            .loc[lambda n: n == 1]
            .index
        )

    def all_fingerprints(cells):
        return np.stack(
            [
                matrix(src[s][src[s].drug.isin(accepted[s])], cells, features, "auc")
                for s in SOURCES
            ],
            axis=2,
        )

    ref_x = all_fingerprints(ref.index)
    supported = np.isfinite(ref_x).sum(axis=(0, 2)) >= 40
    feat_names = np.array(features)[supported]
    ref_x = ref_x[:, supported]
    info = {}
    for s, cellnames in lines.items():
        training = np.array([c in hs[s] for c in cellnames])
        curves = np.stack(
            [
                np.stack(
                    [
                        matrix(
                            src[site][src[site].drug.isin(source_ids[s][site])],
                            cellnames,
                            common,
                            k,
                        )
                        for k in FIELDS
                    ],
                    axis=-1,
                )
                for site in SOURCES
            ],
            axis=2,
        )
        y = matrix(target_raw[target_raw.source.eq(s)], cellnames, common, "auc")
        ypilot = y[:, pilots].copy()
        ypilot[~training] = matrix(
            raw[raw.source.eq(s)], cellnames, [common[i] for i in pilots], "auc"
        )[~training]
        eligible = np.isfinite(curves[:, :, :, 0]).any(2)
        eligible[:, pilots] = False
        keep = np.isfinite(ypilot).all(1) & eligible.any(1)
        if np.any(np.isfinite(y[~training])):
            raise ValueError("Held outcomes reached fit inputs")
        feats = all_fingerprints(cellnames)[:, supported]
        # Common drug anchors must also be exact across sources. Mask any source without
        # exact target identity in both the study's donors and its historical relevance reference.
        xref = ref_x.copy()
        for j, g in enumerate(common):
            ix = list(feat_names).index(g)
            for k, site in enumerate(SOURCES):
                if g not in source_ids[s][site]:
                    xref[:, ix, k] = np.nan
                    feats[:, ix, k] = np.nan
        np.savez_compressed(
            folder / f"{s}_inputs.npz",
            curves=curves[keep].astype("f4"),
            observed_train=y[keep].astype("f4"),
            pilot_observed=ypilot[keep].astype("f4"),
            pilot_indices=pilots,
            training=training[keep],
            models=np.array(cellnames)[keep],
            families=registry.loc[cellnames].PatientID.to_numpy(str)[keep],
            tissues=registry.loc[cellnames].OncotreeLineage.to_numpy(str)[keep],
            score_mask=eligible[keep],
            drug_ids=np.array(common),
            fingerprints=feats[keep].astype("f4"),
            ref_fingerprints=xref.astype("f4"),
            ref_families=ref.PatientID.to_numpy(str),
            source_probe_ids=feat_names.astype(str),
            anchor_indices=np.array([list(feat_names).index(g) for g in common]),
        )
        info[s] = dict(
            training=int(np.sum(keep & training)),
            held=int(np.sum(keep & ~training)),
            reference=len(ref),
            source_probes=len(feat_names),
            pilots=sorted(pnames),
            drugs=common,
            eligible=int(eligible[keep & ~training].sum()),
        )
    write_json(folder / "cohort.json", info)
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    prepare(a.root, a.folder)
