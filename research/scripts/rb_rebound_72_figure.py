"""Plot published scoring outputs for the primary Harvard gate."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(folder,name):
    with gzip.open(folder/f"rb_rebound_72_{name}.json.gz","rt") as source:
        return json.load(source)


def draw(folder,destination):
    frozen, scores, splits = (read(folder,n) for n in ("frozen","scores","threshold"))
    doses=np.array(frozen["doses"])
    early=frozen["predictions"]["0.25"]["24_to_72"]["observed"]
    r=frozen["registered_rounds"]["72"]-1
    r48=frozen["registered_rounds"]["48"]-1
    middle=[frozen["plate48"]["fractions"][str(d)][1][r48] for d in doses]
    late=[scores["plate72"]["fractions"][str(d)][1][r] for d in doses]
    fig,(axis,bar)=plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={"width_ratios":[1.35,1]},constrained_layout=True)
    for label,y,color,marker in [("24 h",early,"#38598a","o"),("48 h",middle,"#a85919","s"),("72 h",late,"#08765d","^")]:
        axis.semilogx(doses,100*np.asarray(y),color=color,marker=marker,label=label,lw=2)
    axis.axhline(75,color="#666",ls="--",lw=1)
    axis.text(.011,71.5,"Vehicle, 75%",color="#555",fontsize=9,va="top")
    axis.set(xlabel="Palbociclib concentration (µM)",ylabel="Nuclei above vehicle threshold (%)",
             ylim=(0,104),xticks=[.01,.1,1,10],xticklabels=["0.01","0.1","1","10"])
    axis.set_title("A   High-dose response reverses",loc="left",fontweight="bold",fontsize=13)
    axis.legend(frameon=False,loc="lower left",ncol=1)
    for i,(key,label) in enumerate([("24_to_48","24–48 h"),("48_to_72","48–72 h")]):
        row=splits["decomposition"][key]["0.25"]["mean"]
        left=0
        for entry,name,color in [("cutoff","Vehicle cutoff","#3182a4"),("treated","Treated distribution","#e99d52")]:
            width=100*row[entry]
            bar.barh(i,width,left=left,color=color,height=.45,label=name if i==0 else None)
            if width>4:
                bar.text(left+width/2,i,f"{width:.1f}",ha="center",va="center",color="white" if entry=="cutoff" else "#352611",fontweight="bold")
            else:
                bar.text(left+width+0.5,i,f"{width:.1f}",ha="left",va="center",color="#6a400e",fontsize=10)
            left+=width
    bar.set(yticks=[0,1],yticklabels=["24–48 h","48–72 h"],xlabel="Mean increase (percentage points)",xlim=(0,36),ylim=(-.65,1.65))
    bar.invert_yaxis()
    bar.set_title("B   Sources of the increase",loc="left",fontweight="bold",fontsize=12)
    bar.legend(loc="lower center",bbox_to_anchor=(.5,-.3),frameon=False,ncol=1)
    for a in (axis,bar):
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("Harvard MCF10A  |  Nuclear fluorescence on registered round 2",fontsize=14,fontweight="bold")
    fig.savefig(destination,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    draw(args.results,args.output)
