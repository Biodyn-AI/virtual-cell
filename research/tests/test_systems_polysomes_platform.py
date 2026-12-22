"""Study 702. No observed assay values or external files."""
import sqlite3
import struct

import numpy as np
import pytest

from scripts import systems_polysomes_platform as assay


def calvin(values,*,chip="HuGene-1_0-st-v1",short=False):
    """Minimal generic intensity file with a second, non-intensity data set."""
    u=lambda x:struct.pack(">I",x)
    raw=lambda x:u(len(x))+x
    wide=lambda x:u(len(x))+x.encode("utf-16be")
    column=bytes([3 if short else 6])+u(2 if short else 4)
    blank=raw(b"file-id")+wide("")+wide("")
    hdr=raw(b"affymetrix-calvin-intensity")+blank+u(3)
    hdr+=wide("affymetrix-array-type")+raw(chip.encode("utf-16be"))+wide("text/plain")
    for key in ["rows","cols"]:
        hdr+=wide("affymetrix-cel-"+key)+raw(u(2))+wide("text/x-calvin-integer-32")
    hdr+=u(1)+raw(b"dummy-parent")+blank+u(0)+u(0)
    group=10+len(hdr)
    name=wide("Default Group")
    first=group+12+len(name)
    other=wide("StdDev")+u(0)+u(1)+wide("StdDev")+bytes([6])+u(4)+u(4)
    second=first+8+len(other)+16
    meta=wide("Intensity")+u(0)+u(1)+wide("Intensity")+column+u(4)
    return (b";\x01"+u(1)+u(group)+hdr+u(0)+u(first)+u(2)+name+
            u(second-16)+u(second)+other+bytes(16)+
            u(second+8+len(meta))+u(0)+meta+np.asarray(values,">u2" if short else ">f4").tobytes())


def xda(values):
    text=b"DatHeader= test HuGene-1_0-st-v1.1sq"
    header=struct.pack("<6i",64,4,2,2,4,len(text))+text+bytes(24)
    return header+b"".join(struct.pack("<ffh",v,1.,9) for v in values)


@pytest.mark.parametrize("build",[calvin,xda,lambda x:calvin(x,short=True)])
def test_two_cel_formats_roundtrip_and_truncation(build):
    values=[1,4,2,8]
    payload=build(values)
    np.testing.assert_equal(assay.cel(payload,size=2),values)
    for wrong in [payload[:25],payload[:-10],b"??"+payload[2:]]:
        with pytest.raises(ValueError):
            assay.cel(wrong,size=2)
    with pytest.raises(ValueError):
        assay.cel(payload,size=3)


def test_cell_type_rejection():
    with pytest.raises(ValueError):
        assay.cel(calvin([1,2,3,4],chip="HuEx-1_0-st-v1"),size=2)
    with pytest.raises(ValueError):
        assay.cel(xda([1,2,3,4]).replace(b"HuGene",b"Wrong!"),size=2)


def test_probe_rules_ties_controls_and_missingness():
    design=dict(site="Trento",probe=np.array(["A","B","C","D"]),owner=np.array([0,1,1,2]),
                count=np.array([1,2,1,0]),genes=np.array(["AA","BB","CC","DD"]))
    payload=(b"FEATURES\tFeatureNum\tProbeName\tControlType\tgProcessedSignal\n"
             b"DATA\t0\tX\t1\t1\nDATA\t1\tA\t0\t4\nDATA\t2\tA\t0\t16\n"
             b"DATA\t3\tB\t0\t8\nDATA\t4\tC\t0\t16\nDATA\t5\tD\t0\t32\n")
    m=assay.measure(design,payload)
    np.testing.assert_allclose(m["level"],[-.5,0.,1.5,np.nan])
    np.testing.assert_allclose(m["above"],[0.,.5,1.,np.nan])
    for wrong in [payload.replace(b"D\t0",b"E\t0"),payload.replace(b"5\tD",b"4\tD"),
                  payload.replace(b"32",b"-1"),payload.replace(b"32",b"nan")]:
        with pytest.raises(ValueError):
            assay.measure(design,wrong)


def test_repeated_fids_removed_even_across_excluded_sets():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        create table featureSet(fsetid,transcript_cluster_id,type,crosshyb_type);
        create table core_mps(fsetid,transcript_cluster_id,meta_fsetid);
        create table pmfeature(fid,x,y,fsetid);
        insert into featureSet values(1,111,1,1),(2,222,1,3);
        insert into core_mps values(1,111,111),(2,222,222);
        insert into pmfeature values(1,0,0,1),(2,1,0,1),(2,1,0,2),(4,1,1,1);
        """)
        probes,owners=assay.coordinates(db,{"111":0,"222":1},size=2)
        np.testing.assert_equal(probes,[0,3])
        np.testing.assert_equal(owners,[0,0])
        db.execute("update pmfeature set x=0 where fid=4")
        with pytest.raises(ValueError):
            assay.coordinates(db,{"111":0},size=2)


@pytest.mark.parametrize("site,n",[("Trento",4),("Brown",3)])
def test_rotations_separate_roles_and_held_pairs(site,n):
    choices=assay.assignments(site)
    assert len(choices)==n
    for i,rotation in enumerate(choices,1):
        assert rotation["index"]==i
        parts=[list(rotation[key].values()) for key in ("features","withheld")]
        parts+=[list(sum(rotation[key].values(),())) for key in ("controls","exposed")]
        assert [len(g) for g in parts]==[2,2,2*(n-1),2*(n-1)]
        assert len(set(sum(parts,[])))==4*n
        packet=lambda x:dict(genes=np.array(["A","B"]),count=np.array([1,2]),
                             level=np.array([x,x]),above=np.array([.5,.75]))
        ref={k:packet(2-j) for j,k in enumerate(parts[0])}
        np.testing.assert_equal(assay.feature_matrix(rotation,ref)[1],[2,1,1,.75,.75,1])
        outcomes={k:packet(3 if k in rotation["exposed"]["poly"] else 1) for k in parts[2]+parts[3]}
        np.testing.assert_allclose(assay.response(rotation,outcomes)["y"],[2,2])
        with pytest.raises(ValueError):
            assay.response(rotation,outcomes | ref)
        with pytest.raises(ValueError):
            assay.feature_matrix(rotation,ref | outcomes)
