"""Apply the published DeepMeta graph checkpoint to the separately held adherent cultures."""

import argparse
import ast
from collections import defaultdict
import gzip
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SOURCE = "2026-12-05-organoid-deepmeta"
HELD = "2026-12-05-organoid-adherent-transfer"
# The published mapping matches broad OncotreeLineage; the combined esophagus/stomach group receives Stomach.
TISSUE = {
    "Esophagus/Stomach": ("iStomachCancer1511", "Stomach"),
    "Prostate": ("iProstateCancer1560", "Prostate"),
    "Uterus": ("iEndometrialCancer1713", "Uterus"),
    "Bowel": ("iColorectalCancer1750", "Colon - Sigmoid"),
    "Ovary/Fallopian Tube": ("iOvarianCancer1620", "Ovary"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def pathway_features(nodes, mapping, membership, expressed):
    """Match the author's all-expressed complex filter and union its human pathway memberships."""
    kept = {}
    empty_pathways = np.zeros_like(next(iter(membership.values())))
    for node in nodes:
        symbols = {g for factor in node.split(" and ") for g in mapping.get(factor, [])}
        active = [membership[g] for g in symbols if g in membership]
        if symbols.issubset(expressed) and len(",".join(symbols)) > 1:
            # R rowSums preserves a zero vector for an expressed node with zero pathway columns.
            kept[node] = np.maximum.reduce(active) if active else empty_pathways
    return kept


def ranks(y, pred, axis):
    a = rankdata(y, axis=axis)
    b = rankdata(pred, axis=axis)
    a -= a.mean(axis=axis, keepdims=True)
    b -= b.mean(axis=axis, keepdims=True)
    na = (a * a).sum(axis=axis)
    nb = (b * b).sum(axis=axis)
    corr = np.divide(
        (a * b).sum(axis=axis),
        np.sqrt(na * nb),
        out=np.zeros_like(na),
        where=(na * nb) > 0,
    )
    return np.where(na > 0, corr, np.nan)


def donor_target_ranks(y, pred):
    return ranks(y, pred, 1), ranks(y, pred, 0)


def author_net(source):
    """Load precisely the published model class without running its CLI entry point."""
    import torch
    from torch_geometric.nn import GATv2Conv

    code = source / "DeepMeta/scripts/model/pred_enzyme.py"
    tree = ast.parse(code.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Net")
    ns = {"torch": torch, "GATv2Conv": GATv2Conv}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(code), "exec"), ns)
    model = ns["Net"]()
    weights = torch.load(source / "DeepMeta.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def forecast(root):
    import torch
    import networkx as nx
    from torch_geometric.utils import from_networkx
    import torch_geometric

    torch.set_num_threads(3)
    src = root / "source-archives"
    d = src / SOURCE
    dest = root / "analyses" / SOURCE
    dest.mkdir(exist_ok=True, parents=True)
    model = author_net(d)
    genes = (d / "model_gene_order.txt").read_text().splitlines()
    fnames = (d / "pathway_symbols.txt").read_text().splitlines()
    membership = np.fromfile(d / "pathway_membership.uint8", dtype=np.uint8).reshape(
        (len(fnames), 3247), order="F"
    )
    membership = dict(zip(fnames, membership))
    mapping = defaultdict(list)
    for r in pd.read_csv(d / "enzyme_mapping.tsv", sep="\t").itertuples():
        if isinstance(r.ensembl_id, str) and isinstance(r.symbol, str):
            mapping[r.ensembl_id].append(r.symbol)
    roster = pd.read_csv(root / "analyses" / HELD / "roster.csv")
    rows = roster[roster.OncotreeLineage.isin(TISSUE)].copy()
    old = d / "DeepMeta/data"
    train = set(pd.read_csv(old / "train_cell_info_random_exp.csv").cell)
    original_test = set(pd.read_csv(old / "test_cell_info.csv").cell)
    assert (
        train == set(pd.read_csv(old / "all_cell_info.csv").cell) - original_test
        and len(train) == 684
    )
    registry = pd.read_csv(old / "Model.csv").set_index("ModelID")
    # Two author-held example lines replay the full published pipeline before scoring the receiving cohort.
    sentinel = [
        sorted(i for i in original_test if registry.loc[i, "OncotreeLineage"] == t)[0]
        for t in ("Bowel", "Ovary/Fallopian Tube")
    ]
    release = json.loads((d / "training_rna_release.json").read_text())
    old_fn = d / "22q4_expression.csv"
    # The download receipt records MD5; compare the fixed raw bytes before using any development profiles.
    h = hashlib.md5()
    with old_fn.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    assert h.hexdigest() == release["expression"]["computed_md5"]
    hist = pd.read_csv(old_fn, index_col=0)
    assert (
        train.issubset(hist.index)
        and set(sentinel).issubset(hist.index)
        and not set(rows.ModelID) & train
    )
    # Contemporary expression uses Entrez keys, which also resolve renamed historic symbols.
    historical_keys = [re.fullmatch(r"(.+) \((\d+)\)", name) for name in hist.columns]
    assert all(historical_keys)
    ids = [m[2] for m in historical_keys]
    labels = [m[1] for m in historical_keys]
    assert len(set(labels)) == len(labels) and set(genes) <= set(labels)
    hist.columns = labels
    median = hist.loc[sorted(train)].median(axis=0)
    cube = {}
    for path in sorted((src / HELD / "expression").glob("*.json.gz")):
        with gzip.open(path) as f:
            cube.update(json.load(f))
    # Keep historical expression names and apply the matching historic-to-current Entrez map.
    median_used = {label for label, ident in zip(labels, ids) if ident not in cube}
    required_imputed = sorted(median_used & set(genes))
    assert np.isfinite(median[required_imputed]).all()
    all_ids = rows.ModelID.tolist() + sentinel
    x_by_id = {}
    for mid in rows.ModelID:
        profile = {}
        for g, ident in zip(labels, ids):
            v = cube.get(ident, {}).get(mid)
            profile[g] = median[g] if v is None or not np.isfinite(v) else v
        x_by_id[mid] = profile
    for mid in sentinel:
        x_by_id[mid] = hist.loc[mid].to_dict()
    normals = pd.read_csv(
        old / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct",
        sep="\t",
        skiprows=2,
    )
    normals = (
        normals[~normals.Name.str.contains("PAR")]
        .drop(columns="Name")
        .set_index("Description")
    )
    normals = np.log2(normals + 1.01).groupby(level=0).mean().loc[genes]
    supported = set(pd.read_csv(old / "train_genes.csv").id)
    by_tissue = {}
    estimates = {}
    sentinel_error = {}
    for mid in all_ids:
        lineage = (
            rows.set_index("ModelID").loc[mid, "OncotreeLineage"]
            if mid not in sentinel
            else registry.loc[mid, "OncotreeLineage"]
        )
        net_name, normal = TISSUE[lineage]
        profile = x_by_id[mid]
        if net_name not in by_tissue:
            edges = pd.read_csv(
                old / "meta_net/EnzGraphs" / (net_name + "_enzymes_based_graph.tsv"),
                sep="\t",
            )
            by_tissue[net_name] = nx.from_pandas_edgelist(
                edges, source="from", target="to"
            )
        graph = by_tissue[net_name]
        feats = pathway_features(
            graph.nodes, mapping, membership, {g for g, v in profile.items() if v > 1}
        )
        sub = nx.Graph(graph.subgraph(list(feats)))
        node_ids = list(sub.nodes)
        edge = from_networkx(sub).edge_index
        node_x = torch.tensor(
            np.stack([feats[n] for n in node_ids]), dtype=torch.float32
        )
        ratio = np.array([profile[g] for g in genes]) / normals[normal].to_numpy()
        if not np.isfinite(ratio).all():
            raise ValueError("Nonfinite gene expression input")
        expr = torch.tensor(ratio, dtype=torch.float32)[None, :].expand(
            len(node_ids), -1
        )
        with torch.inference_mode():
            # The original published forward method applies all three GAT layers and the tumor expression encoder.
            prob = torch.sigmoid(model(node_x, edge, expr)).flatten().numpy()
        estimates[mid] = {k: float(v) for k, v in zip(node_ids, prob) if k in supported}
        print(mid, len(node_ids), len(estimates[mid]), flush=True)
    ref = pd.read_csv(old / "test_preV2.csv")
    for mid in sentinel:
        other = ref[ref.cell == mid].set_index("gene_name")["preds_raw"]
        common = sorted(set(estimates[mid]) & set(other.index))
        a = np.array([estimates[mid][k] for k in common])
        b = other.loc[common].to_numpy()
        assert len(common) > 100
        sentinel_error[mid] = {
            "common_nodes": len(common),
            "pearson": float(np.corrcoef(a, b)[0, 1]),
            "mean_abs": float(abs(a - b).mean()),
            "max_abs": float(abs(a - b).max()),
        }
    # Gene-level evaluation excludes complex nodes and ambiguous mappings across the entire model whitelist.
    single = {n: mapping.get(n, []) for n in supported if " and " not in n}
    single = {n: sorted(set(ss))[0] for n, ss in single.items() if len(set(ss)) == 1}
    freq = pd.Series(list(single.values())).value_counts()
    nodes = sorted(n for n, g in single.items() if freq[g] == 1)
    matrix = np.array(
        [[estimates[i].get(n, np.nan) for n in nodes] for i in rows.ModelID]
    )
    dst = dest / "probability.npz"
    np.savez_compressed(
        dst,
        ids=rows.ModelID.to_numpy(str),
        donors=rows.PatientID.to_numpy(str),
        primary=rows.primary.to_numpy(bool),
        nodes=nodes,
        genes=[single[n] for n in nodes],
        probability=matrix,
    )
    current_donors = json.loads(
        (
            src / "2026-12-05-broad-organoid-cohort-metadata/depmap_model_metadata.json"
        ).read_text()
    )["PatientID"]
    train_donors = {current_donors[i] for i in train if current_donors.get(i)}
    if len([i for i in train if current_donors.get(i)]) != len(train):
        raise ValueError("Incomplete present-day development donor map")
    donor_overlap = sorted(train_donors & set(rows.PatientID))
    if donor_overlap:
        raise ValueError(
            f"Development patients overlap receiving assay: {donor_overlap}"
        )
    network_symbols = {
        g
        for graph in by_tissue.values()
        for node in graph
        for v in node.split(" and ")
        for g in mapping.get(v, [])
    }
    network_imputed = sorted(network_symbols & median_used)
    receipt = {
        "model_sha256": digest(d / "DeepMeta.pt"),
        "frozen_forecast_sha256": digest(dst),
        "training_release": release,
        "development_lines": len(train),
        "modern_development_donors": len(train_donors),
        "modern_training_recipient_donor_overlap": donor_overlap,
        "source_overlap_exact_model": sorted(set(rows.ModelID) & train),
        "primary_n": int(rows.primary.sum()),
        "sensitivity_n": len(rows),
        "unsupported": roster.loc[
            ~roster.ModelID.isin(rows.ModelID), ["ModelID", "OncotreeLineage"]
        ].to_dict("records"),
        "required_inputs": len(genes),
        "required_input_medians": required_imputed,
        "network_input_medians": network_imputed,
        "imputed_22q4_development_medians": {
            g: float(median[g])
            for g in sorted(set(required_imputed) | set(network_imputed))
        },
        "sentinel_comparison": sentinel_error,
        "torch": torch.__version__,
        "pyg": torch_geometric.__version__,
    }
    (dest / "forecast_seal.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    )
    return receipt


def evaluate(root):
    """Compare every method on identical rows and columns after verifying the saved prediction seal."""
    dest = root / "analyses" / SOURCE
    frozen = dest / "probability.npz"
    cert = json.loads((dest / "forecast_seal.json").read_text())
    assert digest(frozen) == cert["frozen_forecast_sha256"]
    study = root / "analyses" / HELD
    with np.load(frozen) as f:
        ids = f["ids"]
        all_genes = f["genes"]
        primary = f["primary"]
        deep = f["probability"]
        donors = f["donors"]
    out = {}
    for cohort, mask in (
        ("primary", primary),
        ("sensitivity", np.ones(len(primary), dtype=bool)),
    ):
        for panel, fname in (
            ("all", "project_forecasts.npz"),
            ("shared", "shared_forecasts.npz"),
        ):
            with (
                np.load(study / fname) as preds,
                np.load(study / "outcomes.npz") as outcomes,
            ):
                effects = dict(zip(outcomes["genes"], range(len(outcomes["genes"]))))
                pi = {g: i for i, g in enumerate(preds["genes"])}
                ii = {m: i for i, m in enumerate(outcomes["ids"])}
                qi = {m: i for i, m in enumerate(preds["ids"])}
                rids = ids[mask]
                good = np.array(
                    [
                        i
                        for i, g in enumerate(all_genes)
                        if g in pi and g in effects and np.isfinite(deep[mask, i]).all()
                    ],
                    dtype=int,
                )
                genes = all_genes[good]
                actual = -outcomes["outcomes"][
                    np.ix_([ii[m] for m in rids], [effects[g] for g in genes])
                ]
                observed = np.isfinite(actual).all(0)
                actual = actual[:, observed]
                genes = genes[observed]
                good = good[observed]
                scores = {"DeepMeta": deep[np.ix_(np.where(mask)[0], good)]}
                candidates = [
                    "anchored_433",
                    "conventional_plus_0.5",
                    "conventional_plus_0",
                    "calibration_median",
                ]
                if panel == "shared":
                    candidates += ["raw_trplet", "specialized_anchor_433"]
                allf = preds["forecasts"]
                methods = preds["methods"].tolist()
                for m in candidates:
                    scores[m] = -allf[methods.index(m)][
                        np.ix_([qi[x] for x in rids], [pi[g] for g in genes])
                    ].astype(float)
            row = {}
            col = {}
            metrics = {}
            rng = np.random.default_rng(11639)
            weights = rng.multinomial(len(rids), [1 / len(rids)] * len(rids), 4000)
            for m, score in scores.items():
                row[m], col[m] = donor_target_ranks(actual, score)
                assert np.isfinite(row[m]).all()
                # Common random permutations preserve gene identity and break the mapping to donors.
                ry = rankdata(actual, axis=0)
                rp = rankdata(score, axis=0)
                ry -= ry.mean(0)
                rp -= rp.mean(0)
                den = np.sqrt((ry * ry).sum(0) * (rp * rp).sum(0))
                terms = np.divide(rp, den, out=np.zeros_like(rp), where=den > 0)
                valid = (ry * ry).sum(0) > 0
                table = terms[:, valid] @ ry[:, valid].T / valid.sum()
                perm = np.random.default_rng(52191)
                null = [
                    table[np.arange(len(rids)), perm.permutation(len(rids))].sum()
                    for _ in range(3999)
                ]
                dmean = float(np.nanmean(col[m]))
                p = (1 + sum(float(z) >= dmean - 1e-12 for z in null)) / 4000
                metrics[m] = dict(
                    mean_target_spearman=float(row[m].mean()),
                    mean_donor_spearman=dmean,
                    donor_permutation_p_greater=p,
                    individual_target_spearman=dict(
                        zip(donors[mask].tolist(), row[m].tolist())
                    ),
                )
            paired = {}
            for m in candidates:
                delta = row["DeepMeta"] - row[m]
                paired[m] = dict(
                    mean_target_spearman_gain=float(delta.mean()),
                    paired_donor_ci95=np.quantile(
                        weights @ delta / len(rids), [0.025, 0.975]
                    ).tolist(),
                    mean_donor_spearman_gain=float(
                        np.nanmean(col["DeepMeta"] - col[m])
                    ),
                )
            out[cohort + "_" + panel] = dict(
                n_donors=len(rids),
                n_genes=len(genes),
                n_finite_donor_rank_genes=int(np.isfinite(col["DeepMeta"]).sum()),
                genes=genes.tolist(),
                methods=metrics,
                paired_deepmeta_vs=paired,
            )
    result = {
        "scope": "Supplementary retrospective comparison; fixed published DeepMeta with original development-cohort RNA imputation",
        "forecast_sha256": cert["frozen_forecast_sha256"],
        "forecast_provenance": cert,
        "comparisons": out,
    }
    (dest / "score.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return result


def pair_accuracy(observed, forecast, pairs):
    """Fraction of target-gene donor comparisons won, weighting within-tissue pairs equally."""
    left, right = np.array(pairs).T
    truth = np.sign(observed[left] - observed[right])
    guess = np.sign(forecast[left] - forecast[right])
    hits = np.where(truth == 0, np.nan, (1 + truth * guess) / 2)
    return float(np.nanmean(np.nanmean(hits, axis=1)))


def within_tissue(root):
    """Exploratory within-lineage check after the pre-specified pooled rankings were reviewed."""
    dest = root / "analyses" / SOURCE
    with gzip.open(dest / "independent_rank_inputs.json.gz") as f:
        panels = json.load(f)
    lineages = (
        pd.read_csv(root / "analyses" / HELD / "roster.csv")
        .set_index("ModelID")
        .OncotreeLineage
    )
    report = {}
    for panel, arrays in panels.items():
        labels = lineages.loc[arrays["donor_model_ids"]].to_numpy()
        groups = [
            np.flatnonzero(labels == label).tolist() for label in sorted(set(labels))
        ]
        pairs = [p for group in groups for p in combinations(group, 2)]
        shuffles = []
        for ordering in product(*(permutations(group) for group in groups)):
            idx = np.arange(len(labels))
            for group, ordered in zip(groups, ordering):
                idx[group] = ordered
            shuffles.append(idx)
        obs = np.array(arrays["actual"])
        methods = {}
        for name, raw in arrays["scores"].items():
            forecast = np.array(raw)
            own = pair_accuracy(obs, forecast, pairs)
            null = [pair_accuracy(obs, forecast[idx], pairs) for idx in shuffles]
            methods[name] = {
                "pair_accuracy": own,
                "exact_permutation_p_greater": float(
                    np.mean(np.array(null) >= own - 1e-12)
                ),
            }
        report[panel] = {
            "tissue_donor_counts": dict(zip(*np.unique(labels, return_counts=True))),
            "within_tissue_donor_pairs": len(pairs),
            "permutations": len(shuffles),
            "methods": methods,
        }
        report[panel]["tissue_donor_counts"] = {
            k: int(v) for k, v in report[panel]["tissue_donor_counts"].items()
        }
    (dest / "within_tissue.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["forecast", "evaluate", "within_tissue"])
    parser.add_argument("root", type=Path)
    opt = parser.parse_args()
    {"forecast": forecast, "evaluate": evaluate, "within_tissue": within_tissue}[
        opt.action
    ](opt.root)
