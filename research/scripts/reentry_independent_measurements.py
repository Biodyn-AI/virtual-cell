"""Read the published DNA-content and S/(G1+S) experiments for the mixed initial state."""
from hashlib import sha256
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.optimize import minimize

FRISA="4b662b72e2201d74f245a4e90cc2d590420f67cffcd2275400ddfe3848db4d35"
WI38="e192e093e782df96750d9f73dd7704e2f417944cf3bbaf96930b3216f78ecad1"


def frisa(path):
    if sha256(path.read_bytes()).hexdigest()!=FRISA:
        raise ValueError("Changed Frisa source")
    # Markers on a 1075 x 550 display of crop [0,392,768,785] of the native PNG.
    # The long modeled sigmoid curves beyond the last observation are excluded.
    rows={}
    for line,hours,ys,top in (
        ("Frisa_BJ1",[6,8,10,12,14],[417,416,414,407,377],76),
        ("Frisa_RPE1",[2,4,6,8,10,12],[412,406,405,395,392,359],73),
    ):
        rows[line]={"hours":hours,"S_conditional":((417-np.array(ys))*100/(417-top)).tolist(),
                    "view_y":ys,"view_y_0":417,"view_y_100":top}
    return rows


def wi38(path):
    if sha256(path.read_bytes()).hexdigest()!=WI38:
        raise ValueError("Changed Sun source")
    img=np.asarray(Image.open(path).convert("L"))
    rectangles=[(76,335,44,270),(395,650,39,265),(700,956,42,268),
                (1001,1260,43,269),(1296,1552,41,267),(1590,1849,40,266)]
    thresholds=(1.2,1.35,1.5,1.65,1.8)
    traces=[]
    for left,right,top,base in rectangles:
        values=[]
        for margin in (1,2,3):
            mask=img[top+2:base-margin,left+2:right-1]
            height=np.clip((255.-mask)/204.,0,1).sum(axis=0)
            xs=np.arange(left+2,right-1)
            # The largest early DNA peak estimates 2N. The horizontal axis origin
            # calibrates a true zero for fluorescence intensity on the linear PI plot.
            lower=int(.18*len(xs)); upper=int(.48*len(xs))
            mode=float(np.argmax(np.convolve(height,np.ones(3)/3,mode="same")[lower:upper])+lower+xs[0])
            width=mode-left
            fractions={str(g):float(100*np.interp(left+g*width,xs,np.cumsum(height[::-1])[::-1])/height.sum()) for g in thresholds}
            values.append((mode,fractions))
        traces.append({"modal_pixel":values[1][0],"percent_above":values[1][1],
                       "edge_sensitivity":[v[1] for v in values],"rectangle":[left,right,top,base]})
    initial=traces[1]["percent_above"]
    gates=np.array([initial["1.2"],initial["1.8"]])/100
    mat=np.array([[.8,1],[.2,1]])
    pure=np.linalg.solve(mat,gates).tolist()
    constrained=minimize(lambda z:np.sum((mat@z-gates)**2),np.clip(pure,0,1),method="SLSQP",
                         bounds=((0,1),(0,1)),constraints={"type":"ineq","fun":lambda z:1-sum(z)},tol=1.e-12)
    if not constrained.success:raise ValueError(constrained.message)
    return {"hours":[0,3,6,24,48],"asynchronous":traces[0],"traces":traces[1:],
            "initial_unconstrained":pure,"initial":constrained.x.tolist()}


def shin(raw):
    main=raw/"mTOR-pages.txt"
    if sha256(main.read_bytes()).hexdigest()!="47894c226caa9a7cc5e126acfdf531a81adfb9530f96f9c36c86608f4ac62c37":
        raise ValueError("Changed Shin main PDF text")
    chart=main.read_text().split("\f")[3].splitlines()
    groups=lambda ln:[float(i) for i in re.findall(r"\((\d+\.?\d*)%?\)",ln)]
    if "FBS" not in chart[6] or groups(chart[11])[:2]!=[6.15,39.3]:
        raise ValueError("Unexpected Shin treatment annotations")
    gate_rows=[e for e in ET.parse(raw/"shin-supp-gates.html").iter() if e.tag.endswith("}word")]
    def gate(x,y):
        vals=[float(e.text.strip("()%")) for e in gate_rows
              if abs(float(e.get("xMin"))-x)<1 and abs(float(e.get("yMin"))-y)<1]
        if len(vals)!=1:raise ValueError((x,y))
        return vals[0]
    return {"hours":[0,24],"S":[gate(81,144),groups(chart[11])[1]],
            "G2M":[gate(94,184),groups(chart[19])[3]],
            "sources":"Fig S1A 24h deprivation, Fig 1B after 24h restoration"}
