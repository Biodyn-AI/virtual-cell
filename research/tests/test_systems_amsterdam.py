from io import BytesIO

import numpy as np
import pytest

from scripts import systems_amsterdam as study


GENES = np.array(list("ABCDEF"))
KEYS = [f"ENSG{j:011}" for j in range(len(GENES))]
LOOKUP = {k:j for j,k in enumerate(KEYS)}
NAMES = ["ARH01_"+n+k for n in ("17","25") for k in "HLM"]
HEADER = ["Geneid","Chr","Start","End","Strand","Length"] + [
    f"/p/{name}_Aligned.sortedByCoord.out.bam" for name in NAMES + ["ARH01_2H"]]


def table(values, columns=HEADER):
    prefix=[b"# Program:featureCounts v2.0.1; fixture", "\t".join(columns).encode()]
    # Nonregistered values deliberately cannot be converted to text or counts.
    rows=[(key+"\t-\t-\t-\t-\t-\t"+"\t".join(map(str,row))).encode()+b"\t\xff"
          for key,row in values]
    return BytesIO(b"\n".join(prefix+rows)+b"\n")


def example():
    return [(KEYS[0]+".11",[2,4,8,2,4,8]),
            (KEYS[1],[1,2,4,1,2,4]),
            (KEYS[2],[0,0,0,2,4,8]),
            (KEYS[3],[0]*6),
            (KEYS[4],[1]*6),
            (KEYS[4]+".8",[1]*6),
            (KEYS[5],["NA",1,2,3,4,5]),
            (KEYS[3]+"+chr",["bad"]*6),
            ("ENSG90000000001",["bad"]*6)]


def test_registration_and_scaling():
    assert study.SELECTED==NAMES
    counts,coverage=study.read_counts(table(example()),HEADER,LOOKUP,len(GENES))
    bank,scales,positive=study.normalize(GENES,counts,minimum=2)
    assert positive==2 and coverage["duplicated_coding_genes"]==1
    assert coverage["incomplete"]==1 and coverage["unsupported_identifier"]==1
    assert coverage["unmapped"]==1 and coverage["joint_zero"]==1
    np.testing.assert_array_equal(bank["valid"],[True,True,True,True,False,False])
    np.testing.assert_allclose(scales,[.5,1,2,.5,1,2])
    np.testing.assert_allclose(bank["paired_log2fc"][:4],np.broadcast_to([[0],[0],[np.log2(5)],[0]],(4,3)),atol=1.e-14)
    assert np.isnan(bank["paired_log2fc"][-2:]).all()
    assert study.replay(table(example()),LOOKUP,bank,scales)["log2_gap"]<1.e-12
    with pytest.raises(ValueError):
        study.normalize(GENES,counts,minimum=3)


def test_even_log_median():
    # Normalization uses the midpoint of the two log contrasts.
    counts=np.array([[4,4,4,4,4,4],[1,4,16,1,4,16]],float)
    _,factors,_=study.normalize(GENES[:2],counts,minimum=2)
    np.testing.assert_allclose(factors,[.5,1,2,.5,1,2])


@pytest.mark.parametrize("bad",[-1,1.3,"inf","NaN","x"])
def test_noncounts_fail(bad):
    with pytest.raises(ValueError):
        study.read_counts(table([(KEYS[0],[bad]*6)]),HEADER,LOOKUP,len(GENES))


def test_columns_and_protection(tmp_path):
    with pytest.raises(ValueError):
        study.read_counts(table(example(),HEADER[:-1]),HEADER,LOOKUP,len(GENES))
    allowed=tmp_path/"a.txt"
    guard=study.guard(tmp_path,[allowed],tmp_path/"out")
    guard("open",(str(allowed),"rb",0))
    guard("open",(str(tmp_path/"out"/"inputs"/"Amsterdam.json"),"rb",0))
    for blocked in ("inputs/x.npz","book.xlsx","score_only/Amsterdam.npz","unexpected.txt"):
        with pytest.raises(PermissionError):
            guard("open",(str(tmp_path/blocked),"rb",0))
    with pytest.raises(PermissionError):
        guard("socket.connect",())


def test_independent_mapping_rejects_shared_identifier():
    records=[dict(status="Approved",symbol=s,ensembl_gene_id=k) for s,k in zip(GENES,KEYS)]
    records.append(dict(status="Approved",symbol="NONCODING",ensembl_gene_id=KEYS[0]))
    assert study.mapping(GENES,KEYS,records)==study.remap(GENES,KEYS,records)==dict(list(LOOKUP.items())[1:])
