"""Exploratory paired audit of simultaneous surface-marker estimation in studies 211 and 212.

Run from repository root with the archived local experiment volumes mounted.
Stage the verified donor summaries on the external volume before building aggregate tables.
"""

import argparse
import csv
import gzip
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_population_retrospective import SIZES, fields, verify
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_score import GRID, WIDTHS

RESULTS = Path("results")
PUBLIC = "kumo+transfer_tabdpt"
METHODS = ("population", PUBLIC, "marginal")
METRICS = ("loss", "mean", "centered", "flattened", "shuffled", "fraction_mae_pp")
SITES = ("Newcastle", "MGB", "Chongqing", "HCC")
DRAWS = 65536
SEED = 211212


def measure(cdf, observed, widths):
    """Report one row per marker. All averages are across query cells within one donor."""
    residual = cdf - observed
    shift = residual.mean(axis=0)
    total = np.square(residual).mean(axis=0) @ widths
    mean = np.square(shift) @ widths
    centered = np.square(residual - shift).mean(axis=0) @ widths
    np.testing.assert_allclose(mean + centered, total, atol=1e-12, rtol=0)
    flattened = np.square(cdf.mean(axis=0) - observed).mean(axis=0) @ widths
    # Under a uniform permutation the forecast and response covariance vanishes.
    shuffled = flattened + cdf.var(axis=0) @ widths
    fractions = np.abs(shift) @ widths * 100 / widths.sum()
    return np.column_stack((total, mean, centered, flattened, shuffled, fractions))


def verify_ids(query, reference, outcome):
    if (
        query.shape != (768,)
        or reference.shape != (128,)
        or len(set(query) | set(reference)) != 896
        or not np.array_equal(query, outcome)
    ):
        raise ValueError("Duplicate, overlapping or differently ordered cells")


def donor_scores(root, bank, token):
    path = root / "calibration" / (token + ".npz")
    ids, predictions = load_forecast(root, path, bank)
    with np.load(path) as pilot, np.load(root / "outcomes" / path.name) as observed:
        verify_ids(ids, pilot["reference_ids"], observed["ids"])
        y, reference = observed["y"], pilot["y"]
    if (
        y.shape != (768, 7)
        or reference.shape != (128, 7)
        or any(t.dtype.kind not in "ui" or t.min() < 0 for t in (y, reference))
    ):
        raise ValueError("Invalid count matrix")
    observed = (y[..., None] <= GRID[:-1]).astype(float)
    names = bank["methods"]
    population = predictions[names.index("population")].astype(float)
    a, b = [predictions[names.index(k)].astype(float) for k in PUBLIC.split("+")]
    empirical = (reference[..., None] <= GRID[:-1]).mean(0)
    ref = np.broadcast_to(empirical, population.shape)
    np.testing.assert_array_equal(ref, predictions[names.index("marginal")])
    return np.stack(
        [measure(p, observed, WIDTHS) for p in (population, (a + b) / 2, ref)]
    )


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stage(folder):
    """Derive small sufficient statistics, never caching query outcomes or participant IDs."""
    folder.mkdir(exist_ok=True, parents=True)
    records, hashes, labels = {}, {}, {}
    for stem, protocol, nominee in [
        ("reserve", 211, "population"),
        ("acquisition", 212, "antibody"),
    ]:
        hashes.update(verify(RESULTS, stem))
        receipt = json.loads((RESULTS / f"repeat_{stem}_recovery.json").read_bytes())
        root = Path(receipt["working"])
        release = RESULTS / f"repeat_{stem}_scores.json.gz"
        with gzip.open(release, "rb") as stream:
            report = json.load(stream)
        replay = json.loads((root / "replay.json").read_bytes())
        if (
            replay["score_sha256"] != hashes[str(release)]
            or report["protocol"] != protocol
            or report["nominee"] != nominee
            or report["grid"] != GRID.tolist()
            or report["markers"] != list(TARGETS)
            or set(report["sites"]) != set(SIZES[stem])
        ):
            raise ValueError("Changed protocol, panel or release")
        names = next(iter(report["sites"].values()))["methods"]
        labels[stem] = names
        for site in SIZES[stem]:
            if site == "HCC_all":
                continue
            row = report["sites"][site]
            n = SIZES[stem][site]
            donors = row["donors"]
            path = root / (site + "_bank.json")
            bank = json.loads(path.read_bytes())
            hashes[path.name] = digest(path)
            if (
                hashes[path.name] != replay["sites"][site]["bank_sha256"]
                or row["methods"] != names
                or len(donors) != n
                or donors != sorted(set(donors))
                or len(set(map(str, row["pools"]))) != n
                or not set(donors) <= bank["entries"].keys()
            ):
                raise ValueError("Changed bank or participant roster")
            scores = np.asarray(row["marker_scores"])
            losses = np.asarray(row["scores"])
            np.testing.assert_array_equal(scores.mean(1), losses)
            # Preserve the fixed leader and all 780 alternative columns for reanalysis.
            public = names[:38] + ["cytovi"]
            public += [
                a + "+" + b for j, a in enumerate(public) for b in public[j + 1 :]
            ]
            indices = [names.index(k) for k in public]
            if (
                len(indices) != 780
                or public[losses[:, indices].mean(0).argmin()] != PUBLIC
            ):
                raise ValueError("Public and conventional field changed")
            records[site + "_public"] = scores[:, :, indices]
            records[site + "_global"] = losses
            columns = [names.index(k) for k in METHODS]
            summaries = []
            for j, token in enumerate(donors):
                measured = donor_scores(root, bank, token)
                np.testing.assert_allclose(
                    measured[:, :, 0], scores[j][:, columns].T, rtol=0, atol=1e-11
                )
                summaries.append(measured)
                if (j + 1) % 10 == 0 or j + 1 == n:
                    print(site, j + 1, "of", n, flush=True)
            records[site] = np.stack(summaries)
            del row, losses, scores
        del report
    fields(labels["reserve"], labels["acquisition"])
    np.savez_compressed(
        folder / "verified.npz",
        **records,
        **labels,
        public=public,
        sha256=json.dumps(hashes, sort_keys=True),
    )
    print("Staged", digest(folder / "verified.npz"), flush=True)


def gain(candidate, rival):
    return 100 * (rival - candidate) / rival


def influence(paired):
    """Paired shape (method, donor, marker), lower loss is better."""
    win = paired[0] < paired[1]
    result = {
        "better_marker_histogram": np.bincount(
            win.sum(1), minlength=win.shape[1] + 1
        ).tolist(),
        "better_donors": int((paired[0].mean(1) < paired[1].mean(1)).sum()),
    }
    marker = paired.mean(1)
    result["leave_marker_pct"] = gain(*(marker.sum(1, keepdims=True) - marker)).tolist()
    donor = paired.mean(2)
    result["leave_donor_range_pct"] = np.percentile(
        gain(*(donor.sum(1, keepdims=True) - donor)), [0, 100]
    ).tolist()
    return result


def simultaneous(point, draws):
    sd = draws.std(axis=0, ddof=1)
    if not np.all(sd > 0):
        raise ValueError("Undefined standardized deviation")
    radius = np.quantile((np.abs(draws - point) / sd).max(axis=1), 0.95) * sd
    return np.stack((point - radius, point + radius), axis=-1)


def verify_rival(losses, names, saved):
    if names[-1] != METHODS[0]:
        raise ValueError("The population column must be last in the comparison")
    means = losses.mean(0)
    winner = means[:-1].argmin()
    counts = int((losses[:, -1] < losses[:, winner]).sum())
    rank = int(1 + (means < means[-1]).sum())
    if (
        names[winner] != saved["winner"]
        or rank != int(saved["rank"])
        or counts != int(saved["donors_favoring_nominee"])
    ):
        raise ValueError("Retrospective rank, winner or count mismatch")
    pct = gain(means[-1], means[winner])
    np.testing.assert_allclose(
        [means[-1], means[winner], pct],
        [float(saved[k]) for k in ("loss", "rival_loss", "gain_pct")],
        rtol=0,
        atol=1e-10,
    )
    return {
        "winner": names[winner],
        "rank": rank,
        "entries": len(names),
        "gain_pct": pct,
        "better_donors": counts,
    }


def verify_components(site, values):
    """The 212 archive reported antibody-relative differences. Subtract its two contrasts."""
    original = site in SIZES["reserve"]
    stem, name = ("reserve", "population") if original else ("acquisition", "antibody")
    path = RESULTS / f"repeat_{name}_diagnosis.json"
    receipt = json.loads((RESULTS / f"repeat_{stem}_recovery.json").read_bytes())
    if digest(path) != receipt["outputs_sha256"][str(path)]:
        raise ValueError("Diagnosis receipt changed")
    differences = json.loads(path.read_bytes())["sites"][site]["contrasts"]
    for j, marker in enumerate(TARGETS):
        for k, term in enumerate(("total", "shift", "centered")):
            delta = differences[PUBLIC][marker][term]["gain"]
            if not original:
                delta -= differences["population"][marker][term]["gain"]
            np.testing.assert_allclose(
                (values[:, 1, j, k] - values[:, 0, j, k]).mean(),
                delta,
                atol=1e-11,
                rtol=0,
            )


def resample(values, rng, draws=DRAWS):
    """One weight vector per draw across all outcomes and competitors of a participant."""
    n = len(values)
    weights = rng.multinomial(n, np.full(n, 1 / n), draws) / n
    total = values.mean(2)
    losses = (weights @ total.reshape(n, -1)).reshape(draws, len(METHODS), -1)
    return contrasts(losses, weights @ values[:, 0, :, 0], weights @ values[:, 1, :, 0])


def contrasts(losses, population, pair):
    """Compute each site's own percentage gains, with its own denominators."""
    a, b, empirical = losses.swapaxes(0, 1)
    return {
        "population_loss": a[:, 0],
        "pair_loss": b[:, 0],
        "reference_loss": empirical[:, 0],
        "mean_only_loss": a[:, 3],
        "shuffled_loss": a[:, 4],
        "pair_mean_only_loss": b[:, 3],
        "population_shift_loss": a[:, 1],
        "pair_shift_loss": b[:, 1],
        "mean_cdf_gain": b[:, 1] - a[:, 1],
        "centered_gain": b[:, 2] - a[:, 2],
        "gain_vs_pair_pct": gain(a[:, 0], b[:, 0]),
        "gain_vs_reference_pct": gain(a[:, 0], empirical[:, 0]),
        "gain_vs_own_mean_pct": gain(a[:, 0], a[:, 3]),
        "gain_vs_shuffle_pct": gain(a[:, 0], a[:, 4]),
        "pair_gain_vs_own_mean_pct": gain(b[:, 0], b[:, 3]),
        "marker_pct": gain(population, pair),
        "population_fraction_pp": a[:, 5],
        "pair_fraction_pp": b[:, 5],
        "reference_fraction_pp": empirical[:, 5],
        "fraction_gain_vs_pair_pp": b[:, 5] - a[:, 5],
        "fraction_gain_vs_reference_pp": empirical[:, 5] - a[:, 5],
    }


def summarize(point, sampled):
    return {
        key: {
            "estimate": values.item(),
            "interval95": np.quantile(sampled[key], [0.025, 0.975]).tolist(),
        }
        for key, values in point.items()
        if key != "marker_pct"
    }


def equal_site_mean(items):
    """Average site-specific estimands or their bootstrap draws, including local ratios."""
    return {key: np.mean([x[key] for x in items], axis=0) for key in items[0]}


def public_deviations(differences, weights):
    """Standardize all public paired contrasts. Process the draw matrix in blocks."""
    n = len(differences)
    mean = differences.mean(0)
    se = differences.std(0) / np.sqrt(n)
    if not np.all(se > 0):
        raise ValueError("Undefined standardized public comparison")
    centered = ((differences - mean) / se).reshape(n, -1)
    maximum = np.empty(len(weights))
    for start in range(0, len(weights), 512):
        draws = weights[start : start + 512] @ centered
        np.abs(draws, out=draws)
        maximum[start : start + len(draws)] = draws.max(axis=1)
    return mean, se, maximum


def analyze(cache):
    with (RESULTS / "repeat_population_retrospective.csv").open() as stream:
        scores = {(r["site"], r["endpoint"]): r for r in csv.DictReader(stream)}
    rng = np.random.default_rng(SEED)
    archive = np.load(cache)
    inputs = json.loads(archive["sha256"].item())
    for stem in ("reserve", "acquisition"):
        if any(inputs[k] != v for k, v in verify(RESULTS, stem).items()):
            raise ValueError("Cache does not match released scores")
    old, new, public = (
        archive[k].tolist() for k in ("reserve", "acquisition", "public")
    )
    groups = fields(old, new)
    if public + ["population"] != groups["conventional"]:
        raise ValueError("Method order does not match")
    report = {
        "retrospective": True,
        "fixed_rival": PUBLIC,
        "seed": SEED,
        "draws": DRAWS,
        "methods": METHODS,
        "markers": TARGETS,
        "metrics": METRICS,
        "sites": {},
        "verified": inputs,
        "cache_sha256": digest(cache),
    }
    marker_rows, estimates, draws = [], [], []
    public_rng = np.random.default_rng(SEED)
    deviations = []
    for site in SITES:
        original = site in SIZES["reserve"]
        role = "original" if original else "retrospective"
        names = old if original else new
        losses = archive[site + "_global"]
        idx = {k: i for i, k in enumerate(names)}
        competitors = {
            key: verify_rival(
                losses[:, [idx[k] for k in field]], field, scores[site, key]
            )
            for key, field in groups.items()
            if key != "complete" or not original
        }
        values = archive[site]
        verify_components(site, values)
        # Compare partially reconstructed population profiles to reference-only estimates.
        by_marker = values[:, :, :, 0]
        np.testing.assert_allclose(
            by_marker.mean(2), losses[:, [idx[k] for k in METHODS]], atol=1e-11, rtol=0
        )
        influence_stats = influence(by_marker[:, :2].transpose(1, 0, 2))
        m = values.mean(0)
        point = contrasts(m.mean(1)[None], m[0, :, 0][None], m[1, :, 0][None])
        sampled = resample(values, rng)
        estimates.append(point)
        draws.append(sampled)
        means = m.mean(1)
        share = 100 * point["centered_gain"].item() / (means[1, 0] - means[0, 0])
        report["sites"][site] = dict(
            role=role,
            participants=len(values),
            original_scores=competitors,
            **influence_stats,
            centered_share_pct=share,
            paired=summarize(point, sampled),
        )
        # Winner chosen per marker on this test set is for context only.
        alternatives = archive[site + "_public"]
        conventional = alternatives.mean(0)
        n = len(values)
        weights = public_rng.multinomial(n, np.full(n, 1 / n), DRAWS) / n
        deviations.append(
            public_deviations(alternatives - by_marker[:, 0, :, None], weights)
        )
        best = conventional.argmin(axis=1)
        for j, marker in enumerate(TARGETS):
            a, b, ref = m[:, j]
            oracle = conventional[j, best[j]]
            marker_rows.append(
                {
                    "site": site,
                    "role": role,
                    "donors": len(values),
                    "marker": marker,
                    "population_loss": a[0],
                    "pair_loss": b[0],
                    "reference_loss": ref[0],
                    "gain_pct": point["marker_pct"][0, j],
                    "donors_improved": int(
                        (by_marker[:, 0, j] < by_marker[:, 1, j]).sum()
                    ),
                    "mean_cdf_gain": b[1] - a[1],
                    "centered_gain": b[2] - a[2],
                    "best_public": public[best[j]],
                    "best_public_loss": oracle,
                    "gain_vs_best_pct": gain(a[0], oracle),
                    "population_fraction_pp": a[5],
                    "pair_fraction_pp": b[5],
                    "reference_fraction_pp": ref[5],
                    "gain_vs_own_mean_pct": gain(a[0], a[3]),
                }
            )
    archive.close()
    # Site-specific changes receive equal weight. No participant is resampled across sites.
    report["average_of_sites"] = summarize(
        equal_site_mean(estimates), equal_site_mean(draws)
    )
    per_site = np.array([x["gain_vs_pair_pct"].item() for x in estimates])
    report["leave_site_pct"] = {
        s: np.delete(per_site, i).mean() for i, s in enumerate(SITES)
    }
    band = simultaneous(
        np.concatenate([x["marker_pct"][0] for x in estimates]),
        np.column_stack([x["marker_pct"] for x in draws]),
    )
    for row, limits in zip(marker_rows, band, strict=True):
        row.update(simultaneous_lower_pct=limits[0], simultaneous_upper_pct=limits[1])
    # A retrospective sensitivity to all public method choices. These bounds are
    # for absolute score differences, separate from fixed-pair percentage bands.
    critical = np.quantile(np.maximum.reduce([d[2] for d in deviations]), 0.95)
    report["public_critical"] = float(critical)
    for i, (mean, se, _) in enumerate(deviations):
        for j in range(len(TARGETS)):
            row = marker_rows[i * len(TARGETS) + j]
            row.update(
                best_public_gain=mean[j].min(),
                all_public_simultaneous_lower=(mean[j] - critical * se[j]).min(),
                all_public_simultaneous_upper=(mean[j] + critical * se[j]).min(),
            )
    return report, marker_rows


def plot(report, rows):
    """Fixed-comparator changes in the original metric and the assay-level readout."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    palette = [
        "#155064",
        "#437f95",
        "#83b3b9",
        "#aad0cb",
        "#f7f5ef",
        "#e7c7a6",
        "#d99961",
        "#af5422",
    ]
    ink, sea, amber = "#183346", "#007a74", "#a74417"
    site_names = ["Newcastle (54)", "MGB (92)", "Chongqing (40)", "UCSF HCC (15)"]
    with plt.rc_context(
        {
            "font.size": 9,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bccbd3",
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.1), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.10, h_pad=0.17)
        titles = [
            "A   Loss reduction versus the public pair (%)",
            "B   Donors by number of markers improved",
            "C   Benefit of cell-specific forecasts",
            "D   Fraction above count thresholds",
        ]
        y = np.arange(len(SITES))
        for ax, title in zip(axes.flat, titles, strict=True):
            ax.set_title(
                title, fontsize=11, weight="bold", loc="left", color=ink, pad=13
            )
            ax.set_yticks(y, site_names)
            ax.set_ylim(3.5, -0.5)
            ax.tick_params(length=0, pad=5)
            ax.axhline(1.5, lw=1, color="#abbcc5", zorder=2)
        ax = axes[0, 0]
        gains = np.array([r["gain_pct"] for r in rows]).reshape(4, 7)
        limit = np.max(np.abs(gains))
        cmap = LinearSegmentedColormap.from_list("diverging", [amber, "#faf7f0", sea])
        ax.imshow(gains, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(np.arange(len(TARGETS)), TARGETS, rotation=35, ha="right")
        for k, row in enumerate(rows):
            i, j = divmod(k, len(TARGETS))
            value = row["gain_pct"]
            uncertain = (
                row["simultaneous_lower_pct"] <= 0 <= row["simultaneous_upper_pct"]
            )
            ax.text(
                j,
                i,
                f"{value:+.1f}" + ("*" if uncertain else ""),
                ha="center",
                va="center",
                color="white" if abs(value) > limit * 0.63 else ink,
                fontsize=8,
            )
        positive = sum(r["simultaneous_lower_pct"] > 0 for r in rows)
        label = f"{positive}/{len(rows)} simultaneous 95% lower bounds above zero"
        ax.set_xlabel(
            label if positive == len(rows) else "* Simultaneous 95% band includes zero"
        )
        ax = axes[0, 1]
        counts = np.array(
            [report["sites"][s]["better_marker_histogram"] for s in SITES]
        )
        pct = 100 * counts / counts.sum(1, keepdims=True)
        left = np.zeros(len(y))
        for k in range(7, -1, -1):
            if counts[:, k].sum() == 0:
                continue
            ax.barh(
                y, pct[:, k], left=left, height=0.60, label=str(k), color=palette[7 - k]
            )
            for i, width in enumerate(pct[:, k]):
                if width > 8:
                    ax.text(
                        left[i] + width / 2,
                        i,
                        str(counts[i, k]),
                        ha="center",
                        va="center",
                        color="white" if k >= 6 or k == 0 else ink,
                        fontsize=8,
                    )
            left += pct[:, k]
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of donors (%)")
        ax.legend(
            ncol=8,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.21),
            frameon=False,
            handlelength=1,
            handletextpad=0.3,
            columnspacing=0.7,
            title="Markers improved",
        )
        for ax, key, xlabel in [
            (
                axes[1, 0],
                "gain_vs_own_mean_pct",
                "Loss reduction vs donor-mean forecast (%)",
            ),
            (
                axes[1, 1],
                "fraction_gain_vs_pair_pp",
                "MAE reduction vs public pair (percentage points)",
            ),
        ]:
            values = [report["sites"][s]["paired"][key] for s in SITES]
            points = np.array([x["estimate"] for x in values])
            limits = np.array([x["interval95"] for x in values])
            ax.axvline(0, color="#7c8f9b", lw=0.8)
            ax.errorbar(
                points,
                y,
                xerr=np.abs(limits.T - points),
                color=sea,
                lw=2,
                fmt="o",
                capsize=3,
            )
            ax.set_xlabel(xlabel)
            ax.grid(axis="x", color="#dbe4e6", lw=0.6)
            ax.set_axisbelow(True)
        fig.savefig(RESULTS / "paper_protein.png", dpi=200)
        fig.savefig(
            RESULTS / "paper_protein.pdf",
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)


def save(folder):
    report, rows = analyze(folder / "verified.npz")
    (RESULTS / "paper_protein.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (RESULTS / "paper_protein_markers.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(report, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="External scratch directory")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Read and verify both full prediction banks",
    )
    args = parser.parse_args()
    if args.replay:
        stage(args.folder)
    save(args.folder)
