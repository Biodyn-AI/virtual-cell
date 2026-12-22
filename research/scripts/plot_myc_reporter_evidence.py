"""Plot published MYC reporters alongside individually identified or source-linked spectra."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def measured_folds(levels):
    return {
        t: levels[e] / levels[v] if levels[e] > 0 and levels[v] > 0 else None
        for t, e, v in (("1h", "128N", "126"), ("24h", "133C", "131N"))
    }


def measurements(primary, correspondence, offset_audit=None, additional_audit=None):
    rows = []
    independent = set()
    named = (offset_audit or {}).get("named_source_acquisition")
    for hit in primary["MYC"]:
        if hit["peptide_q"] > 0.01:
            continue
        key = hit["fraction"], hit["scan"], hit["panel_sequence"]
        independent.add(key)
        shares = hit["parent_share_by_extra_window_mz"]
        rows.append(
            dict(
                sequence=key[2],
                fraction=key[0],
                scan=key[1],
                kind="independent",
                fold=hit["raw_egf_pbs"],
                nominal_share=shares["0"]["10"],
                flank_share=shares["0.1"]["10"],
            )
        )
    for sequence, summary in correspondence["peptides"].items():
        for match in summary["matching_spectra"]:
            key = match["fraction"], match["scan"], sequence
            corrected = named and key == (named["fraction"], named["scan"], "SESGSPSAGGHSKPPHSPLVLK")
            if key in independent or (not match["mass_compatible"] and not corrected):
                continue
            levels = match["raw_reporters"]
            shares = (
                named["conditional_share"]
                if corrected
                else match["precursor_hypotheses"][0]["conditional_flank_shares"]
            )
            supported = (
                corrected
                and named["winner"] == sequence
                and named["proteins"] == ["sp|P01106|MYC_HUMAN"]
                and named["matched_ions"] >= 4
                and named["spectrum_q"] <= 0.01
                and named["peptide_q"] <= 0.01
            )
            fold = measured_folds(levels)
            rows.append(
                dict(
                    sequence=sequence,
                    fraction=key[0],
                    scan=key[1],
                    kind="corrected" if supported else "source",
                    fold=fold,
                    nominal_share=shares["0"]["10"],
                    flank_share=shares["0.1"]["10"],
                )
            )
    if additional_audit:
        settings = additional_audit["settings"]
        qualified = {}
        for grade in (settings["registered"], settings["negative_isotope"]):
            for hit in grade["observations"]:
                if hit["shift"] == 0 and hit["qualified_named_MYC"]:
                    qualified.setdefault((hit["fraction"], hit["scan"], hit["sequence"]), hit)
        for row in settings["registered"]["observations"]:
            if row["shift"] != 0:
                continue
            key = row["fraction"], row["scan"], row["sequence"]
            shares = qualified.get(key, {}).get("winner_parent_share") or row["conditional_source_isotope_share"]
            rows.append(dict(sequence=key[2], fraction=key[0], scan=key[1],
                             kind="corrected" if key in qualified else "source",
                             fold=measured_folds(row["raw_reporters"]),
                             nominal_share=shares["0"]["10"] if shares else None,
                             flank_share=shares["0.1"]["10"] if shares else None))
    return rows


def read_json(file):
    if file.suffix == ".gz":
        with gzip.open(file, "rt") as source:
            return json.load(source)
    return json.loads(file.read_bytes())


def draw(primary, correspondence, published, output, offset_audit=None, additional_audit=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    rows = measurements(primary, correspondence, offset_audit, additional_audit)
    groups = defaultdict(list)
    for row in rows:
        groups[row["sequence"]].append(row)
    # Arrange peptides along the deposited P01106 sequence. Original-peptide
    # ratios remain visible even if the spectrum did not pass either linkage.
    sequences = [
        "SESGSPSAGGHSKPPHSPLVLK",
        "DYPAAKR",
        "SSDTEENVK",
        "SSDTEENVKRR",
        "RTHNVLER",
        "THNVLER",
        "LISEEDLLR",
        "EQLKHKLEQLR",
        "HKLEQLR",
    ]
    if set(sequences) != set(published["peptides"]):
        raise ValueError("Unexpected deposited MYC panel")
    color = {"independent": "#006d75", "source": "#a44613", "corrected": "#5d438c"}
    symbol = {"independent": "o", "source": "^", "corrected": "P"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.05, 1.05, 0.94]}, sharey=True
    )
    fig.subplots_adjust(left=0.239, right=0.985, bottom=0.23, top=0.795, wspace=0.18)
    fig.text(
        0.022, 0.954, "MYC peptide evidence after EGF treatment", fontsize=19, fontweight="bold", va="top"
    )
    fig.text(
        0.022,
        0.891,
        "MCF10A cells  ·  One multiplexed experiment  ·  Each row is a deposited MYC peptide",
        fontsize=11,
        color="#43464a",
    )
    for axis, title in zip(axes, ("1 hour", "24 hours", "Compatible precursor share")):
        axis.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=13)
        axis.set_ylim(len(sequences) - 0.36, -0.64)
        axis.tick_params(axis="y", length=0, labelsize=9.5)
        for i in range(len(sequences)):
            axis.axhline(i, color="#e5e9e8", lw=0.8, zorder=0)
    axes[0].set_yticks(
        range(len(sequences)), [seq + " *" if i == 0 else seq for i, seq in enumerate(sequences)]
    )
    ticks = [1 / 32, 1 / 8, 1 / 2, 1, 2]
    all_ratios = [value for row in rows for value in row["fold"].values() if value is not None]
    all_ratios += [r[key] for r in published["peptides"].values() for key in ("early_fold", "late_fold")]
    for axis, time, key in zip(axes[:2], ("1h", "24h"), ("early_fold", "late_fold")):
        axis.set_xscale("log", base=2)
        axis.set_xlim(min(min(all_ratios) * 0.8, 0.026), max(2.35, max(all_ratios) * 1.15))
        axis.set_xticks(ticks, ["1/32", "1/8", "1/2", "1", "2"])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.axvline(1, ls="--", lw=1, color="#777d7c", zorder=1)
        axis.set_xlabel("EGF / matched PBS", labelpad=7)
        for i, seq in enumerate(sequences):
            axis.scatter(
                published["peptides"][seq][key],
                i,
                marker="D",
                s=43,
                facecolor="white",
                edgecolor="#6a6e71",
                linewidth=1.1,
                zorder=2,
            )
            qualified = groups[seq]
            for j, item in enumerate(qualified):
                value = item["fold"][time]
                if value is None:
                    continue
                offset = (j - (len(qualified) - 1) / 2) * min(0.13, 0.43 / max(1, len(qualified)))
                axis.scatter(
                    value,
                    i + offset,
                    marker=symbol[item["kind"]],
                    s=27,
                    facecolor=color[item["kind"]],
                    edgecolor=color[item["kind"]],
                    lw=0.8,
                    zorder=3,
                )
    purity = axes[2]
    purity.set_xlim(-0.03, 1.04)
    purity.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    purity.set_xlabel("Share of survey-window intensity", labelpad=7)
    for i, seq in enumerate(sequences):
        qualified = groups[seq]
        for j, item in enumerate(qualified):
            nominal, flank = item["nominal_share"], item["flank_share"]
            if nominal is None or flank is None:
                continue
            offset = (j - (len(qualified) - 1) / 2) * min(0.13, 0.43 / max(1, len(qualified)))
            y = i + offset
            c = color[item["kind"]]
            purity.plot([nominal, flank], [y, y], color=c, lw=1.35, zorder=2)
            purity.scatter(flank, y, s=39, marker="s", facecolor="white", edgecolor=c, lw=0.85, zorder=2)
            purity.scatter(nominal, y, s=25, marker=symbol[item["kind"]], facecolor=c, edgecolor=c, zorder=3)
    handles = [
        Line2D([], [], marker="D", ms=6, mfc="white", mec="#6a6e71", ls="", label="Deposited peptide ratio"),
        Line2D(
            [],
            [],
            marker="o",
            ms=6,
            color=color["independent"],
            ls="",
            label="Primary sequence identification",
        ),
        Line2D(
            [], [], marker="^", ms=6, color=color["source"], ls="", label="Quantitative source match only"
        ),
    ]
    if any(row["kind"] == "corrected" for row in rows):
        handles.append(
            Line2D(
                [],
                [],
                marker="P",
                ms=6,
                color=color["corrected"],
                ls="",
                label="Secondary sequence identification",
            )
        )
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.018, 0.084),
        ncol=len(handles),
        frameon=False,
        columnspacing=1.55 if len(handles) > 3 else 2.5,
        fontsize=10,
    )
    fig.text(
        0.022,
        0.060,
        "* Ends at the published cleavage lysine. All other panel sequences are distal.",
        fontsize=9,
        color="#43464a",
    )
    fig.text(
        0.022,
        0.026,
        "Filled markers show nominal isolation. Open squares include an extra 0.10 m/z on each edge. Shares use 10 ppm isotope matching.",
        fontsize=9,
        color="#43464a",
    )
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "correspondence", "published", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--offset-audit", type=Path, help="Show the separately checked cleavage-site precursor")
    cli.add_argument("--additional-audit", type=Path, help="Include secondary sequence/source checks from all-scan retrieval")
    args = cli.parse_args()
    draw(
        read_json(args.primary),
        read_json(args.correspondence),
        read_json(args.published),
        args.output,
        read_json(args.offset_audit) if args.offset_audit else None,
        read_json(args.additional_audit) if args.additional_audit else None,
    )
