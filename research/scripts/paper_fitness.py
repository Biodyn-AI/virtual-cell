"""Re-score frozen landmark forecasts on a common two-assay donor panel."""

import argparse
import gzip
import json
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

if __package__:
    from .fresh_organoid_sanger_score import digest, measure
else:
    from fresh_organoid_sanger_score import digest, measure


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METHODS = ("joint_quartiles", "joint_pooled", "median")
LABS = ("Sanger", "Broad")


def locate(index, selected):
    positions = {v: i for i, v in enumerate(index)}
    if len(positions) != len(index) or len(set(selected)) != len(selected):
        raise ValueError("Nonunique axis")
    if not set(selected).issubset(positions):
        raise ValueError("Missing axis ID")
    return np.array([positions[k] for k in selected])


def pairs_for(tissues):
    return np.array([(i, j) for i, j in combinations(range(len(tissues)), 2) if tissues[i] == tissues[j]])


def matched_signs(observed, pairs):
    a, b = pairs.T
    signs = np.array([np.sign(values[a] - values[b]) for values in observed])
    mask = np.all(np.isfinite(signs) & (signs != 0), axis=0)
    if not np.all(mask.any(axis=1)):
        raise ValueError("Empty matched pair")
    return signs, mask


def score_pairs(truth_sign, predicted, mask, pairs):
    a, b = pairs.T
    agreement = truth_sign * np.sign(predicted[a] - predicted[b])
    # Opposite ranks score 0, predicted ties 1/2, identical ranks 1.
    return 0.5 + 0.5 * np.mean(agreement, where=mask, axis=1)


def blocks(values, pairs, tissues, omit=None):
    keep = (pairs != omit).all(axis=1) if omit is not None else np.ones(len(pairs), bool)
    labels = tissues[pairs[:, 0]]
    return {str(t): float(values[keep & (labels == t)].mean()) for t in np.unique(labels[keep])}


def average(values, pairs, tissues, omit=None):
    return float(np.mean(list(blocks(values, pairs, tissues, omit).values())))


def assignments(tissues):
    eligible = [np.flatnonzero(tissues == t) for t in np.unique(tissues)]
    for assignment in product(*(permutations(group) for group in eligible)):
        indices = np.arange(len(tissues))
        for group, perm in zip(eligible, assignment):
            indices[group] = perm
        yield indices


def sign_test(differences):
    signs = np.array(list(product((-1, 1), repeat=len(differences))))
    return float(np.mean(np.abs(signs @ differences) >= abs(sum(differences)) - 1e-12))


def identity_test(observed, other_observed, predicted, tissues):
    pairs = pairs_for(tissues)
    signs, mask = matched_signs([observed, other_observed], pairs)
    scores = [
        average(score_pairs(signs[0], predicted[idx], mask, pairs), pairs, tissues)
        for idx in assignments(tissues)
    ]
    # Itertools emits the identity first because every tissue's indices are sorted.
    return {
        "correct": scores[0],
        "null_mean": float(np.mean(scores)),
        "enumerated": len(scores),
        "tail_probability": float(np.mean(np.asarray(scores) >= scores[0] - 1e-12)),
    }


def replacement(observed, predicted, tissues):
    assigned, other, reshuffled = [], [], []
    for i, tissue in enumerate(tissues):
        choices = (tissues == tissue) & (np.arange(len(tissues)) != i)
        if choices.any():
            assigned.append(np.nanmean(np.abs(observed[i] - predicted[i])))
            other.append(np.nanmean(np.abs(observed[i] - predicted[choices])))
            reshuffled.append((assigned[-1] + choices.sum() * other[-1]) / (choices.sum() + 1))
    scores = {
        "n": len(assigned),
        "assigned": float(np.mean(assigned)),
        "other": float(np.mean(other)),
        "reshuffled": float(np.mean(reshuffled)),
        "lower_mae_donors": int(np.sum(np.array(assigned) < np.array(other))),
    }
    for ref in ("other", "reshuffled"):
        scores[f"gain_pct_vs_{ref}"] = (
            100 * (1 - scores["assigned"] / scores[ref]) if scores[ref] else None
        )
    return scores


def loss_permutations(observed, predicted, tissues):
    """Reconcile the historical 14-donor Monte Carlo loss with the eligible denominator."""
    eligible = np.unique(pairs_for(tissues))
    costs = np.stack([np.nanmean(abs(row - predicted), axis=1) for row in observed])
    losses = np.array([costs[eligible, idx[eligible]].mean() for idx in assignments(tissues)])
    return {
        "mean_eligible": float(losses.mean()),
        "gain_all": float((losses.mean() - losses[0]) * len(eligible) / len(tissues)),
        "tail_count": int(np.count_nonzero(losses <= losses[0] + 1e-12)),
        "enumerated": len(losses),
    }


def replacement_omissions(observed, predicted, tissues):
    """Post-score sensitivity. Rebuild the eligible replacements after each deletion."""
    estimates = []
    for omit in np.unique(pairs_for(tissues)):
        keep = np.arange(len(tissues)) != omit
        scores = replacement(observed[keep], predicted[keep], tissues[keep])
        estimates.append(scores["gain_pct_vs_reshuffled"])
    return estimates


def rank_rows(matrices):
    common = np.isfinite(matrices).all(axis=(0, 1))
    return [rankdata(m[:, common], axis=1) / common.sum() for m in matrices]


def ordering(observed, estimates, tissues):
    pairs = pairs_for(tissues)
    signs, mask = matched_signs(observed, pairs)
    physical = score_pairs(signs[0], observed[1], mask, pairs)
    per_pair = np.array([[score_pairs(truth, pred, mask, pairs) for truth in signs] for pred in estimates])
    scores = {
        model: {target: average(per_pair[m, t], pairs, tissues) for t, target in enumerate(LABS)}
        for m, model in enumerate(LABS)
    }
    contrast = per_pair[0, 0] - per_pair[1, 1]
    tissue_deltas = blocks(contrast, pairs, tissues)
    tissue_counts = {k: int((tissues == k).sum()) for k in tissue_deltas}
    deltas = list(tissue_deltas.values())
    omitted = {
        t: float(np.mean([d for u, d in tissue_deltas.items() if u != t]))
        for t in tissue_deltas
        if len(deltas) > 1
    }
    return {
        "targets": observed[0].shape[1],
        "pair_gene_count": int(mask.sum()),
        "pairs": len(pairs),
        "tissue_donors": tissue_counts,
        "predicted": scores,
        "physical": average(physical, pairs, tissues),
        "physical_omissions": [average(physical, pairs, tissues, omit=i) for i in np.unique(pairs)],
        "physical_by_tissue": blocks(physical, pairs, tissues),
        "difference": float(np.mean(deltas)),
        "difference_by_tissue": tissue_deltas,
        "difference_equal_pairs": float(contrast.mean()),
        "sign_flip_two_sided": sign_test(deltas),
        "leave_one_tissue": omitted,
        "leave_one_donor": [average(contrast, pairs, tissues, omit=i) for i in np.unique(pairs)],
        "tissue_diagonal": {lab: blocks(per_pair[k, k], pairs, tissues) for k, lab in enumerate(LABS)},
    }


def read_assay(archive, suffix, panel):
    """Check all records against local receipts before matching on either axis."""
    folder = archive / ("2026-12-05-fresh-sanger-" + suffix)
    prefix = RESULTS / ("fresh_organoid_sanger_" + suffix)
    seal = json.loads(Path(str(prefix) + "_seal.json").read_text())
    with gzip.open(str(prefix) + "_scores.json.gz") as stream:
        scores = json.load(stream)
    record = scores[panel]
    path = f"forecast_{panel}.npz"
    checks = {name: seal["files"][name] for name in (path, "inputs.npz", "forest_axis.npz")}
    checks["held.npz"] = record["held_sha256"]
    if checks[path] != record["forecast_sha256"]:
        raise ValueError(f"{suffix} forecast receipt mismatch")
    for filename, wanted in checks.items():
        if digest(folder / filename) != wanted:
            raise ValueError(f"{suffix} unverified {filename}")
    with (
        np.load(folder / "inputs.npz") as inputs,
        np.load(folder / "held.npz") as held,
        np.load(folder / path) as bank,
        np.load(folder / "forest_axis.npz") as forest,
    ):
        for ids in (held["ids"], inputs["ids"], seal["ids"]):
            np.testing.assert_array_equal(bank["ids"], ids)
        np.testing.assert_array_equal(inputs["patients"], seal["people"])
        np.testing.assert_array_equal(inputs["patients"], record["donors"])
        np.testing.assert_array_equal(inputs["tissues"], record["tissues"])
        genes = bank["genes"]
        pilot = forest["pilot"]
        if len(pilot) != 190 or set(genes) & set(pilot):
            raise ValueError("Invalid pilot panel")
        forecasts = bank["values"][locate(bank["methods"], METHODS)]
        if not np.isfinite(forecasts).all():
            raise ValueError("Incomplete forecasts")
        return {
            "checks": checks,
            "genes": genes,
            "patients": inputs["patients"],
            "ids": bank["ids"],
            "tissues": inputs["tissues"],
            "training": inputs["development"],
            "training_pilot": inputs["train_x"][:, locate(inputs["pilot"], pilot)],
            "pilot": pilot,
            "query": inputs["query"][:, locate(inputs["pilot"], pilot)],
            "forecasts": forecasts,
            "truth": held["fitness"][:, locate(held["genes"], genes)],
            "physical": scores.get("physical_agreement", {}).get(panel),
        }


def matched(archive, panel):
    assays = [read_assay(archive, suffix, panel) for suffix in ("ky", "avana")]
    same, cross = assays
    with gzip.open(RESULTS / "fresh_organoid_sanger_avana_roster.json.gz") as stream:
        roster = json.load(stream)["primary"]
    donors = [r["sp"] for r in roster]
    groups = np.array([r["tissue"] for r in roster])
    np.testing.assert_array_equal(same["training"], cross["training"])
    np.testing.assert_array_equal(same["pilot"], cross["pilot"])
    np.testing.assert_array_equal(same["training_pilot"], cross["training_pilot"])
    if len(set(same["training"])) != 146 or len(donors) != 14:
        raise ValueError("Wrong matched sample")
    targets = cross["genes"]
    outcomes, estimates, pilots = [], [], []
    for lab, key in zip(assays, ("cell", "screen")):
        rows, cols = locate(lab["patients"], donors), locate(lab["genes"], targets)
        np.testing.assert_array_equal(lab["ids"][rows], [r[key] for r in roster])
        np.testing.assert_array_equal(lab["tissues"][rows], groups)
        pilots.append(lab["query"][rows])
        outcomes.append(lab["truth"][np.ix_(rows, cols)])
        estimates.append(lab["forecasts"][:, rows][:, :, cols])
    np.testing.assert_array_equal(*pilots)
    if not np.isfinite(pilots).all():
        raise ValueError("Missing pilot value")
    common = np.isfinite(outcomes).all(axis=0)
    outcomes = np.where(common, outcomes, np.nan)
    profiles = [measure(y, p[0], groups) for y, p in zip(outcomes, estimates)]
    physical = measure(*outcomes, groups)
    np.testing.assert_allclose(physical["mean_rank"], cross["physical"]["mean_rank"], rtol=0, atol=1e-12)
    if panel == "native":
        previous = json.loads((RESULTS / "pancrispr_matched_lab_order.json").read_text())
        if int(common.sum()) != previous["measured"]:
            raise ValueError("Coverage mismatch")
        for score, lab in zip(profiles, ("same_laboratory", "different_laboratory")):
            for field, value in score.items():
                np.testing.assert_allclose(value, previous["profiles"][lab][field], rtol=0, atol=1e-12)
    if len(targets) != {"native": 11154, "primary": 377}[panel]:
        raise ValueError("Unexpected panel size")
    return (
        groups,
        outcomes,
        np.asarray(estimates),
        {
            "cases": len(donors),
            "common": int(common.sum()),
            "pilot_size": pilots[0].shape[1],
            "historical": len(same["training"]),
            "checks": {k: v["checks"] for k, v in zip(LABS, assays)},
            "previous_order_rule": dict(zip(LABS, profiles)),
            "physical_profile_rank": physical["mean_rank"],
        },
    )


def analyze(archive, panel):
    groups, observed, predicted, summary = matched(archive, panel)
    for k, name in enumerate(METHODS):
        summary[name] = ordering(observed, predicted[:, k], groups)
    for controls in summary["median"]["predicted"].values():
        np.testing.assert_array_equal(list(controls.values()), [0.5, 0.5])
    estimates = predicted[:, 0]
    ranked = rank_rows([*observed, *estimates])
    summary["percentile"] = ordering(ranked[:2], ranked[2:], groups)
    summary["identity"] = {}
    for i, lab in enumerate(LABS):
        null = identity_test(observed[i], observed[1 - i], estimates[i], groups)
        np.testing.assert_allclose(null["correct"], summary[METHODS[0]]["predicted"][lab][lab])
        if null["enumerated"] != 576:
            raise ValueError("Wrong permutation set")
        summary["identity"][lab] = {
            "order": null,
            "mae": replacement(observed[i], estimates[i], groups),
            "mae_exact": loss_permutations(observed[i], estimates[i], groups),
            "gain_pct_omissions": replacement_omissions(observed[i], estimates[i], groups),
        }
        check = summary["identity"][lab]
        np.testing.assert_allclose(check["mae"]["reshuffled"], check["mae_exact"]["mean_eligible"])
    return summary


def plot(summary, path):
    """Plot all four tissue strata and both endpoints on the larger panel."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    blue, rust, ink = "#007283", "#b74817", "#263748"
    settings = {
        "font.size": 8,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "svg.fonttype": "none",
        "svg.hashsalt": "paper-fitness",
    }
    with mpl.rc_context(settings):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(7.5, 3.05), gridspec_kw={"width_ratios": [1.38, 1]}
        )
        fig.subplots_adjust(left=0.179, right=0.958, bottom=0.22, top=0.79, wspace=0.44)
        for ax, title in zip(
            (left, right), ("A    Within-tissue donor ordering", "B    Donor identity gain")
        ):
            ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=23)
            ax.tick_params(length=0, pad=4)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e1e6e9", linewidth=0.6)
        main = summary["joint_quartiles"]
        tissues = main["tissue_donors"]
        height = np.arange(len(tissues) + 1)[::-1]
        labels = {"Peripheral Nervous System": "PNS", "Head and Neck": "Head and neck"}
        left.set_yticks(
            height, [f"{labels.get(lab, lab)} ({n})" for lab, n in tissues.items()] + ["Mean by tissue"]
        )
        left.set(ylim=(-0.5, 4.5), xlim=(44, 64), xticks=[45, 50, 55, 60], xlabel="Correct order (%)")
        left.axvspan(44, 64, ymin=0, ymax=0.2, facecolor="#f0f3f5", zorder=-1)
        left.axvline(50, color="#7f8893", linewidth=1, ls="--")
        positions = []
        for lab in LABS:
            by_tissue = main["tissue_diagonal"][lab]
            positions.append(
                100 * np.array([by_tissue[t] for t in tissues] + [main["predicted"][lab][lab]])
            )
        left.hlines(height, *positions, color="#a3aeb6", lw=1.6)
        for x, lab, color, shape in zip(positions, LABS, [blue, rust], ["o", "s"]):
            left.plot(x, height, shape, color=color, ms=5, label=lab)
        agreement = [main["physical_by_tissue"][t] for t in tissues] + [main["physical"]]
        left.plot(100 * np.array(agreement), height + 0.17, "D", color=ink, ms=3, label="Assay agreement")
        left.legend(
            ncol=3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            frameon=False,
            columnspacing=0.7,
            borderaxespad=0,
            handlelength=1,
            handletextpad=0.3,
            fontsize=7,
        )
        left.get_yticklabels()[-1].set_fontweight("bold")
        right.set(
            xlim=(-0.12, 8),
            ylim=(-0.5, 1.5),
            yticks=[1, 0],
            yticklabels=LABS,
            xticks=[0, 2, 4, 6, 8],
            xlabel="MAE reduction vs reshuffling (%)",
        )
        right.axvline(0, color="#7f8893", lw=0.9)
        for y, lab, color, shape in zip((1, 0), LABS, (blue, rust), ("o", "s")):
            trial = summary["identity"][lab]
            vals = trial["gain_pct_omissions"]
            estimate = trial["mae"]["gain_pct_vs_reshuffled"]
            right.hlines(y, min(vals), max(vals), color=color, lw=2)
            right.plot(estimate, y, shape, color=color, ms=5)
            right.text(
                max(0.85, estimate),
                y + 0.14,
                f"{estimate:.2f}%",
                color=color,
                ha="center",
                fontweight="bold",
            )
        right.text(
            0.5,
            1.04,
            "Range after omitting one donor",
            ha="center",
            transform=right.transAxes,
            fontsize=6.7,
        )
        fig.savefig(path, metadata={"Date": None}, bbox_inches="tight", pad_inches=0.12)
        svg = path
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Base analyses folder on EXTERNAL_USB")
    args = parser.parse_args()
    evidence = {panel: analyze(args.archive, panel) for panel in ("native", "primary")}
    evidence["protocol_sha256"] = digest(ROOT / "docs" / "paper_fitness_plan.md")
    evidence["scope"] = "Retrospective matched-order analysis. No new evaluation cohort."
    (RESULTS / "paper_fitness.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    plot(evidence["native"], RESULTS / "paper_fitness.svg")
