"""Draw study-level gains of the named native RNA programs versus constant expression."""
import gzip
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def saved(name):
    with gzip.open(ROOT/"results"/(name+".json.gz")) as stream:
        return json.load(stream)


def gain(panels,method):
    return [panels[k]["mae"]["constant"]-panels[k]["mae"][method] for k in ("all","historical")]


def average_clocks(clocks,method):
    rows = [gain(c["panels"],method) for c in clocks]
    return [mean(values) for values in zip(*rows)]


def main():
    osm = saved("osm_egf_count_native_transfer")["primary"]
    lyon = saved("lyon_emt_state_transfer")["outcomes"]
    boston = saved("tgfb_six_day_native_transfer")["cohorts"]["Boston"]
    boston_single = saved("tgfb_six_day_single_cell_transfer")["outcomes"]
    comparisons = [
        ("Early EGF  ·  LIMT arrays",gain(saved("limt_egf_raw_transfer")["summary"]["panels"],"native")),
        ("OSM vs EGF  ·  McLean bulk",gain(osm["bulk"]["OSM_vs_EGF"]["panels"],"integrated")),
        ("OSM vs EGF  ·  control single cells",gain(osm["single"]["shSCR"]["all"]["panels"],"integrated")),
        ("OSM vs EGF  ·  HIF1A knockdown",gain(osm["single"]["shHIF1A"]["all"]["panels"],"integrated")),
        ("TGFβ days 1–5  ·  Lyon single cells",average_clocks([c["whole_library"] for c in lyon.values()],"native_weighted")),
        ("TGFβ days 4–6  ·  Boston arrays",average_clocks(boston.values(),"native_weighted")),
        ("TGFβ days 4–6  ·  Boston single cells",average_clocks([c["whole_library"] for c in boston_single.values()],"native_weighted"))]
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.4),sharey=True)
    fig.subplots_adjust(left=.34,right=.98,bottom=.18,top=.8,wspace=.16)
    for col,ax in enumerate(axes):
        vals=[v[col] for _,v in comparisons]
        ax.barh(range(len(vals)),vals,height=.47,color=["#147669" if v>0 else "#a8492c" for v in vals])
        ax.axvline(0,color="#283432",lw=.9)
        ax.set_xlim(-.16,.16)
        for y,v in enumerate(vals):
            label = f"{v:+.4f}" if abs(v) < .001 else f"{v:+.3f}"
            ax.annotate(label,(v,y),xytext=(3 if v>=0 else -3,0),textcoords="offset points",
                        va="center",ha="left" if v>=0 else "right",fontsize=8,color="#172923")
        ax.set_title(["All eligible RNA targets","Historically difficult targets"][col],fontsize=12,loc="left",pad=11)
        ax.set_xticks([-.1,0,.1]);ax.tick_params(axis="both",length=0,labelsize=9)
        for side in ("top","left","right"):ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c4cec8")
    axes[0].set_yticks(range(len(comparisons)));axes[0].set_yticklabels([n for n,_ in comparisons]);axes[0].invert_yaxis()
    fig.suptitle("Where the native cell predicts RNA changes",x=.03,y=.985,ha="left",fontsize=16,fontweight="bold")
    fig.text(.03,.895,"Reduction in mean absolute log₂ error versus constant expression. Positive values favor the model.",fontsize=10)
    fig.text(.03,.035,"Each row is one comparison. Time points receive equal weight within a row. Coverage varies by assay.",fontsize=9)
    fig.savefig(ROOT/"docs/MCF10A_RNA_STUDY_TRANSFER.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
