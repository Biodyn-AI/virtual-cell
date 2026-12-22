"""Isolation and label ordering of the promoter simulator."""
from pathlib import Path
import numpy as np
import pytest

from scripts.systems_promoters_issue import guard, validate


def test_only_registered_input_roots_are_permitted():
    hook = guard([Path("/Volumes/EXTERNAL_USB/a/issued/full.npz")])
    hook("open",("/Volumes/EXTERNAL_USB/a/issued/full.npz","r",0))
    for forbidden in ("/Volumes/EXTERNAL_USB/a/issued/other.npz",
                      "/Volumes/EXTERNAL_USB/a/score_only/protein.npz",
                      "/tmp/score_only/GSE33538.npz"):
        with pytest.raises(PermissionError):
            hook("open",(forbidden,"r",0))


def test_availability_and_alignment_checked():
    m = {"genes":np.array(["GENE1","GENE2"])}
    s = {"genes":m["genes"], "rna_half_min":np.array([5.,np.nan]),
         "rna_shuffle_min":np.array([5.,np.nan])}
    c = {"genes":m["genes"]}
    validate(m,c,s)
    with pytest.raises(ValueError):
        validate(m,{"genes":m["genes"][::-1]},s)
    s["rna_shuffle_min"][1] = 240.
    with pytest.raises(ValueError):
        validate(m,c,s)
