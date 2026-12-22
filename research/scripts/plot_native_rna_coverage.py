"""Plot all scoreable native transcripts on the matched 24-hour GSE282654 contrast."""
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
archive=json.loads(gzip.decompress((ROOT/"results/native_rna_141_score.json.gz").read_bytes()))
rows=archive["genes"]
subsets=archive["summary"]
fig, ax=plt.subplots(figsize=(7.8,5.0))
fig.subplots_adjust(left=.12,right=.96,top=.84,bottom=.23)
fig.suptitle("Where RNA prediction stops generalizing",x=.08,y=.97,ha="left",weight="bold",fontsize=15)
ax.set_title("117 measured RNAs in MCF10A · 24 h after EGF versus vehicle",loc="left",fontsize=10,color="#455864",pad=10)
groups=[("other_native","94 constitutive RNAs","#809199","|"),
        ("previous_20","20-gene panel","#008374","o"),
        ("known_DUSP6_MYC","DUSP6 and MYC","#8c5908","D"),
        ("remaining_regulated","FOS","#6551a1","^")]
for subset, label, color, marker in groups:
    genes=subsets[subset]["genes"]
    x=[rows[g]["observed_log2"] for g in genes]
    y=[rows[g]["predicted_log2"]["erk_gene_gain"] for g in genes]
    ax.scatter(x,y,s=75 if marker=="|" else 26,marker=marker,color=color,alpha=.8,label=label,zorder=3)
ax.axhline(0,color="#bcc6cb",lw=1)
ax.plot([-3,5],[-3,5],linestyle="--",color="#b7bec2",lw=1,zorder=0)
for name, offset in [("CCNA2",(-4,10)),("DUSP6",(7,2)),("FOS",(-5,-15))]:
    row=rows[name]
    ax.annotate(name,(row["observed_log2"],row["predicted_log2"]["erk_gene_gain"]),xytext=offset,
                textcoords="offset points",ha="right" if offset[0]<0 else "left",fontsize=8,color="#34434c")
ax.set(xlim=(-3.2,5.4),ylim=(-3.2,5.2),xlabel="Measured log₂ fold change",ylabel="Predicted log₂ fold change")
ax.set_xticks(range(-3,6));ax.set_yticks(range(-3,6))
ax.grid(color="#edf0f2",alpha=.8)
ax.spines[["top","right"]].set_visible(False)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=4,columnspacing=1.2,handletextpad=.2,
          fontsize=8,frameon=False)
fig.text(.08,.025,"Gene-specific ERK model. Measurements along the horizontal zero line span both repression and induction.",fontsize=8,color="#415260")
fig.savefig(ROOT/"results/native_rna_coverage_24h.png",dpi=100)
