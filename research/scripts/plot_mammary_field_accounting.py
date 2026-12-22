"""Plot measured components of six-hour field growth in the unsorted Min movies."""
from pathlib import Path
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def main():
    results=Path(__file__).resolve().parents[1]/"results"
    with gzip.open(results/"min_division_counts"/"scores.json.gz") as stream:
        records=json.load(stream)["wells"]
    clocks=range(6,43,6)
    wells=range(1,5)
    fractions=[]
    for clock in clocks:
        rows=[records[f"{well}|{clock}"] for well in wells]
        total=lambda name:sum(row[name] for row in rows)
        splits=total("splits")
        flow=total("starts")-total("ends")
        gain=total("N_end")-total("N")
        if splits+flow!=gain:
            raise ValueError("Nuclear-count ledger did not balance")
        fractions.append(np.array([gain,splits,flow])/total("N"))
    fig,(growth,composition)=plt.subplots(1,2,figsize=(10.5,4.0),gridspec_kw={"width_ratios":[1.2,1]},layout="constrained")
    for axis in (growth,composition):
        axis.spines[["top","right"]].set_visible(False)
        axis.spines[["bottom","left"]].set_color("#a3aab0")
        axis.tick_params(colors="#343a40")
    for values,label,color,marker in zip(np.array(fractions).T,
            ("Net count change","Witnessed divisions","Unmatched entries minus exits"),
            ("#0c5267","#a34b1f","#696370"),("o","s","^")):
        growth.plot(clocks,values,marker=marker,label=label,color=color,lw=2,ms=4)
    growth.axhline(0,color="#a3aab0",lw=.8)
    growth.set(xticks=list(clocks),xlabel="Start of six-hour window (h)",ylabel="Fraction of starting field count",
               title="Visible growth slowed as net track loss rose",ylim=(-.26,.38))
    growth.yaxis.set_major_formatter(PercentFormatter(1))
    growth.legend(loc="lower left",frameon=False,fontsize=8)
    left=np.zeros(4)
    for key,label,color in (("eligible","Eligible at start","#157365"),("other","Visible, ineligible","#8bb8c1"),("later","Mother first seen later","#c6b69d")):
        portion=[]
        for well in wells:
            rows=[records[f"{well}|{h}"] for h in clocks]
            portion.append(sum(r[key] for r in rows)/sum(r["splits"] for r in rows))
        composition.barh(list(wells),portion,left=left,color=color,label=label,height=.52)
        left+=portion
    if not np.allclose(left,1.):
        raise ValueError("Split origin classes are incomplete")
    composition.set(yticks=list(wells),yticklabels=[f"Well {w}" for w in wells],xlim=(0,1),
                    xlabel="Fraction of witnessed divisions",title="Few mothers had a usable history at the start")
    composition.invert_yaxis()
    composition.xaxis.set_major_formatter(PercentFormatter(1))
    composition.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,fontsize=8)
    for axis in (growth,composition):
        axis.title.set_fontsize(11)
        axis.title.set_fontweight("bold")
    fig.savefig(results/"min_division_count_balance.png",dpi=180)


if __name__=="__main__":
    main()
