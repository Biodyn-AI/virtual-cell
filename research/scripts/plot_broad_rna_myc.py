"""Regenerate the release figure from scored archives with Matplotlib."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
rna = json.loads((RESULTS / "broad_rna_cross_cohort_summary.json").read_bytes())["cohorts"]
myc = json.loads((RESULTS / "myc_slow_transcription_comparison.json").read_bytes())["models"]
tmt = json.loads((RESULTS / "myc_mclean_tmt_24h.json").read_bytes())["protein"]["egf_over_pbs_24hr"]
capacity = json.loads((RESULTS / "myc_initiation_capacity.json").read_bytes())["hours"]
fig, (left, right) = plt.subplots(1, 2, figsize=(12.1, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
fig.subplots_adjust(left=.15, right=.97, top=.81, bottom=.27, wspace=.47)
fig.suptitle("EGF response in human MCF10A cells", x=.03, y=.96, ha="left", fontsize=16, weight="bold")
labels = ["GSE6784 · 8 h", "GSE254479 · 15 h", "GSE282654 · 24 h", "GSE53405 · 4 h", "GSE24391 · 8 h"]
keys = ["GSE6784_new_genes", "GSE254479_all_eligible", "GSE282654", "GSE53405", "GSE24391"]
colors = ["#4e626e", "#008b71", "#985c07", "#5c53ad"]
profiles = ["selected", "pooled_promoters", "erk_gene_gain", "mixed_promoters"]
for j, (profile, label, color) in enumerate(zip(profiles, ["Earlier", "Pooled", "Gene-specific", "Mixed"], colors)):
    for i, key in enumerate(keys):
        value = rna[key]["skill_vs_constant"][profile]
        chosen_after = profile == "mixed_promoters" and i < 3
        left.plot(value, i + (j - 1.5)*.14, marker="o", color=color,
                  markerfacecolor="white" if chosen_after else color,
                  markersize=5.5, linestyle="none", label=label if i == 4 else None)
left.axvline(0, color="#687480", linewidth=1)
left.axhline(2.5, color="#dbe0e3", linewidth=1)
left.set_yticks(range(5), labels)
left.set_ylim(4.6, -.6)
left.set_xlim(-.26,.34)
left.xaxis.set_major_locator(MultipleLocator(.1))
left.set_title("Broader RNA predictions", loc="left", weight="bold")
left.set_xlabel("Reduction in mean log₂ error vs no change\nPositive values favor the model")
left.legend(ncol=4, loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(-.32, -.25),
            handlelength=.8, columnspacing=1.1)

late = myc["6h"]["scores"]["Gross_protein_late_h"]
values = [("Gross · antibody", late["observed_fold"], "#172c3d", "D"),
          ("Earlier model", late["parent_fold"], colors[0], "o"),
          ("Maximum with measured RNA¹", [capacity[t]["assays"]["primary"]["maximum_conditional_protein_fold"]
                                            for t in ("24","48")], "#008b71", "s"),
          ("Delayed transcription · 6 h", late["candidate_fold"], "#5c53ad", "^")]
for i, (name, fold, color, marker) in enumerate(values):
    right.plot([0 + .06*(i-1.5), 1 + .06*(i-1.5)], fold, marker=marker, color=color, markersize=6,
               linestyle="none", label=name)
right.plot([-.09], [float(tmt)], marker="X", color="#ad4555", markersize=7, linestyle="none", label="McLean · mass spectrometry")
right.axhline(1, linewidth=1, color="#687480")
right.set_ylim(.74, 1.72)
right.set_xlim(-.3, 1.3)
right.set_xticks([0,1], ["24 h","48 h"])
right.set_ylabel("MYC protein ratio, EGF / PBS")
right.set_title("Late MYC protein", loc="left", weight="bold")
right.legend(loc="upper left", bbox_to_anchor=(-.08,-.12), ncol=2, frameon=False, fontsize=8, handlelength=.8)
for ax in (left, right):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9)
left.grid(axis="x", color="#dbe0e3", linewidth=.55)
right.grid(axis="y", color="#dbe0e3", linewidth=.55)
fig.text(.03,.015,"Hollow circles mark retrospective mixed-model scores.  ¹ Conditional on the native translation law, eIF4E inventory and protein lag.",fontsize=8,color="#415260")
fig.savefig(ROOT / "results/broad_rna_late_myc.png", dpi=107, facecolor="white")
