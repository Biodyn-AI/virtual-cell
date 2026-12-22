"""Synthetic one-clock transfer masks, run omissions and decision logic."""
import numpy as np
import pytest
from scripts import systems_catalyst_transfer_score as s


def fixture():
    x=np.array([[8.,2.,np.nan,2.],[4,2,4,8],[2,1,np.nan,4],[4,1,1,2],[8,1,2,1],[1,np.nan,2,4]])
    primary=np.array([True,True,False,True])
    strict=np.array([True,False,False,True])
    def contrast(z,take):
        delta=np.nanmean(z[:3],0)-np.nanmean(z[3:],0)
        return np.where(take,delta,np.nan)[:,None]
    logs=np.log2(x)
    mean=np.log2(np.nanmean(x[:3],0)/np.nanmean(x[3:],0))
    y=contrast(logs,primary)
    omit=[]
    for j in range(6):
        a,b=[0,1,2],[3,4,5]
        if j in a:
            a.remove(j)
        else:
            b.remove(j)
        delta=logs[a].mean(0)-logs[b].mean(0)
        omit.append(np.where(strict,delta,np.nan)[:,None])
    a=dict(gene=np.array(["A","B","C","A"]),site1=np.arange(4),site2=-np.ones(4,int),
           channel=np.array(["U_S1","V_S2","W_S3","U_S4"]),minutes=np.array([10]),
           log2fc=y,complete=primary,pooled=np.where(primary,mean,np.nan)[:,None],
           n_egf=np.isfinite(x[:3]).sum(0),n_water=np.isfinite(x[3:]).sum(0),
           strict=contrast(logs,strict),centered=contrast(logs-np.median(logs[:,strict],1)[:,None],primary),
           run_order=np.array(s.RUNS),intensities=x,by_run=np.stack(omit))
    graph=dict(genes=np.array(["A","B","C"]),substrate_gene=np.array([0,1,2,0]),
               accession=np.array(list("UVWU")),residue=np.array(list("SSSS")),position=np.arange(1,5))
    return a,graph


def test_recompute_six_run_contrasts_and_support():
    packet,graph=fixture()
    assert s.validate(packet,graph)<1.e-12
    support=np.array([True,False,True,False])
    panels=s.panels(packet,support,dict(other=support))
    assert len(panels)==35
    for kind in ["direct","equal","strict","pooled","centered"]+["omit"+str(j) for j in range(1,7)]:
        np.testing.assert_array_equal(panels["main."+kind][1],panels["hek."+kind][1]|panels["unseen."+kind][1])
    assert panels["unseen.direct"][1].tolist()==[False,True,False,True]
    assert panels["unseen.omit2"][1].tolist()==[False,False,False,True]
    assert panels["main.equal"][2]


@pytest.mark.parametrize("key",["n_egf","run_order","by_run","strict","centered","channel","log2fc",
                                "position","intensities","minutes"])
def test_reject_inconsistencies(key):
    packet,graph=fixture()
    if key=="position":
        graph[key][1]+=10
    elif key in ("run_order","channel"):
        packet[key]=packet[key][::-1]
    elif key=="intensities":
        packet[key][3,0]=-1.
    else:
        packet[key].flat[0]+=1
    with pytest.raises((ValueError,AssertionError)):
        s.validate(packet,graph)


def test_nominee_must_survive_all_strict_omissions():
    rows=[dict(panel="main."+k,comparison="field",gain=.01,lower_97_5=.005,min_drop=.004)
          for k in ["direct","direct"]+["omit"+str(i) for i in range(1,7)]]
    assert s.decisions(rows)["main"]["field"]
    rows[-1]["gain"]=0.
    assert not s.decisions(rows)["main"]["field"]
    assert not s.decisions(rows[:-1])["main"]["field"]
