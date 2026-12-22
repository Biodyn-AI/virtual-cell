from pathlib import Path
import numpy as np
import pytest

from scripts import systems_assembly_issue as issue


@pytest.mark.parametrize("program",["Boston","EMBL","Turku","Amsterdam"])
def test_one_rna_source(program):
    root=Path("/analysis")
    files=issue.sources(root,program)
    assert files["rna"].name==program+".npz" and files["design"].name==program+".json"
    assert files["earlier"].parts[-2:]==(program,"protein.npz")
    assert all("score_only" not in p.parts for p in files.values())
    g=issue.protect(files,root/"out")
    for choice in ["score_only/observations.npz","secret.xlsx","unrelated.json"]:
        with pytest.raises(PermissionError):
            g("open",(str(root/choice),"rb",0))
    with pytest.raises(PermissionError):
        g("socket.connect",())
    g("open",(str(files["rna"]),"rb",0))


def test_wrong_program():
    with pytest.raises(ValueError):
        issue.sources(Path("/root"),"another")


def test_contract():
    genes=np.array(["A","B"])
    y=np.array([.3,np.nan])
    f=dict(genes=genes,minutes=np.array([1440]),log2fc=y[:,None],valid=np.isfinite(y[:,None]))
    np.testing.assert_array_equal(issue.parent.read_rna(f,genes),y)
    with pytest.raises(ValueError):
        issue.parent.read_rna(dict(f,donors=["A"]),genes)
