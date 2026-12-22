import numpy as np
import pytest

from scripts.systems_site_kinetics_issue import mapped, wiring, audit, channel

def test_clamps_copy_paralog_families_exactly_and_ignore_ras():
    nodes = np.array(['RPS6KA1','MAPK1','AKT1','MAPK3','RAS','EGFR'])
    indices,columns = mapped(nodes,{'MAPK1':'ERK','MAPK3':'ERK','AKT1':'AKT','EGFR':'EGFR'})
    assert indices.tolist()==[1,3,2,5]
    assert columns==['ERK','ERK','AKT','EGFR']
    packet = dict(minutes=np.array([0.,2.]),sensors=np.array(['AKT','EGFR','ERK','RAS']),
                  own=np.array([[0.,2.],[0.,3.],[0.,1.],[0.,4.]]))
    assert channel(packet,'own',columns).tolist()==[[0.,0.,0.,0.,0.],[2.,1.,1.,2.,3.]]
    with pytest.raises(ValueError):
        mapped(nodes,{'MAPK2':'ERK'})


def test_receiving_arrays_forbidden(tmp_path):
    path = tmp_path/'classes.npz'
    guard = audit([path])
    guard('open',(str(path),))
    for k in ('Feng60.npz','Gross.npz','/Volumes/EXTERNAL_USB/a.json','score_only/abc.csv'):
        with pytest.raises(PermissionError):
            guard('open',(str(tmp_path/k),))


def test_site_key_and_operation_order_must_match():
    graph = dict(site=np.arange(3),operation=np.array([1,-1,1]),enzyme_gene=np.arange(3),
                 enzyme_accession=np.array(['A','B','C']))
    wiring(graph,dict(graph))
    for name in graph:
        changed = dict(graph)
        changed[name] = np.roll(graph[name],1)
        with pytest.raises(ValueError):
            wiring(graph,changed)
