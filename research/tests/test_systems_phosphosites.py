"""Study 653. Exact PTM identity and separation of chemical and functional effects."""
from dataclasses import replace
import numpy as np
from scipy.sparse import csr_matrix
import pytest

from scripts import systems_phosphosites as ptm


def record(**change):
    fields = dict(SIGNOR_ID="SIGNOR-23", DATABASEA="UNIPROT", DATABASEB="UNIPROT",
                  TYPEA="protein", TYPEB="protein", IDA="K", IDB="Q", PMID="12",
                  DIRECT="t", TAX_ID="9606", RESIDUE="Ser3", SEQUENCE="LLsGRTYV",
                  MECHANISM="phosphorylation", EFFECT="down-regulates activity",
                  MODIFICATIONA="", MODIFICATIONB="", MODULATOR_COMPLEX="", TARGET_COMPLEX="")
    fields.update(change)
    return ptm.extract(fields, {"K":0,"Q":1}, {"K":"MSS", "Q":"LLSGRTYV"})


def test_separate_signs_and_context():
    r, reason = record()
    assert reason=="human" and (r.operation,r.activity,r.orientation)==(1,-1,-1)
    r, reason = record(MECHANISM="dephosphorylation",EFFECT="up-regulates activity",
                       MODIFICATIONA="phosphorylation:Ser2",TAX_ID="10090")
    assert reason=="other" and r.conditional
    assert (r.operation,r.activity,r.orientation)==(-1,1,-1)
    r = record(EFFECT="down-regulates quantity by destabilization")[0]
    assert (r.activity,r.orientation,r.generic)==(0,0,0)
    r = record(EFFECT="up-regulates")[0]
    assert (r.activity,r.orientation,r.generic)==(0,0,1)


@pytest.mark.parametrize("change",[
    dict(MECHANISM="ubiquitination"), dict(DIRECT="f"), dict(IDA="K-2"),
    dict(RESIDUE="Ser4"), dict(RESIDUE="Ser3; Thr6"), dict(RESIDUE="Ser03"),
    dict(SEQUENCE="LLsGR"), dict(SEQUENCE="DLsGRTYV"), dict(RESIDUE="Ser123"),
    dict(PMID="abc"), dict(PMID="12; 37577496"), dict(PMID="36207580"),
    dict(TYPEA="proteinfamily"), dict(TYPEB="complex"), dict(DATABASEA="other")])
def test_bad_provenance_and_noncanonical_evidence(change):
    assert record(**change)[0] is None


def test_ambiguous_hgnc_assignment_excluded():
    assert ptm.unique_accessions(["A|B", "B|C",""])=={"A":0, "C":1}


def test_parallel_claims_do_not_vote_or_duplicate_an_edge():
    r=record()[0]
    y=replace(r, statement="SIGNOR-24", pmids="14", activity=1)
    z=replace(r, statement="SIGNOR-25", pmids="12", enzyme="Q", operation=-1, activity=1)
    mapping={"K":0,"Q":1}
    pack=ptm.assemble([r,y,z],mapping,np.array(["kin","sub"]),np.array(["kin"]),
                      csr_matrix([[0.,0.],[-1.,0.]]))
    assert pack["site_activity"].tolist()==[0] and pack["site_conflict"].tolist()==[True]
    assert pack["site"].tolist()==[0,0]
    assert pack["operation"].tolist()==[1,-1]
    assert pack["edge_conflict"].tolist()==[True,False]
    assert pack["enzyme_node"].tolist()==[0,-1] and pack["substrate_node"].tolist()==[-1]
    assert pack["legacy"].tolist()==[-1,0] and pack["n_pmid"].tolist()==[2,1]
    assert pack["self_edge"].tolist()==[False,True]


def test_co_reported_sites_and_nonfunctional_annotation():
    r=record(EFFECT="unknown")[0]
    y=replace(r, statement="SIGNOR-24", residue="T", position=6)
    p=ptm.assemble([r,y],{"K":0,"Q":1},np.array(["kin","sub"]),np.array(["kin"]),
                   csr_matrix((2,2)))
    assert p["co_reported"].all() and not p["site_conflict"].any()
    assert not p["site_activity"].any()
