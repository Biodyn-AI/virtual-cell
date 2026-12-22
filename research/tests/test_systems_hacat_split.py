"""Study 786. Independent synthetic arithmetic and release checks."""
from email.message import Message
import json
from math import log2
from statistics import median
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import systems_hacat_split as split


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(split,"MIN_GENES",16)
    monkeypatch.setattr(split,"MIN_CHROMOSOMES",6)
    chrom = np.array(list("12345678")*4)
    raw = np.random.default_rng(786).integers(0,20,(len(chrom),2,3)).astype(float)
    raw[0] = 0
    raw[1] = np.nan
    raw[2,0,1] = np.nan
    raw[2,1] = 1.e9
    return raw,chrom


def direct(raw,groups,i,excluded,reps=(0,1,2)):
    """Plain sample arithmetic without a vectorized or shared normalization."""
    if not np.isfinite(raw[i]).all():
        return np.nan
    eligible = [r for r,g in enumerate(groups) if g not in excluded and np.isfinite(raw[r]).all()]
    def arm(a):
        return sum(raw[i,a,j]/median(raw[r,a,j] for r in eligible if raw[r,a,j]>0)
                   for j in reps)/len(reps)
    return log2((arm(1)+.1)/(arm(0)+.1))


def test_every_scale_mask_and_reference(toy):
    raw,chrom = toy
    groups = [int(c)%4 for c in chrom]
    training,test = split.partition(raw,chrom)
    assert set(training)=={"0","1","2","3","01","02","03","12","13","23"}
    assert set(test)=={"y","omit","single"}
    for key,packet in training.items():
        excluded = set(map(int,key))
        assert set(packet)==({"y","calibration"} if len(key)==1 else {"y"})
        for name,values in packet.items():
            assert values.shape==(32,) and values.dtype==np.float64
            wanted = [np.nan if g in excluded else direct(raw,groups,i,
                      excluded|{g} if name=="calibration" else excluded)
                      for i,g in enumerate(groups)]
            np.testing.assert_allclose(values,wanted,rtol=0,atol=2.e-15)
    for i,g in enumerate(groups):
        np.testing.assert_allclose(test["y"][i],direct(raw,groups,i,{g}),rtol=0,atol=2.e-15)
        for j in range(3):
            others = [k for k in range(3) if j!=k]
            for name,reps in (("omit",others),("single",[j])):
                assert test[name].shape==(3,32)
                np.testing.assert_allclose(test[name][j,i],direct(raw,groups,i,{g},reps),
                                           rtol=0,atol=2.e-15)
    assert test["y"][0]==0 and np.isnan(test["y"][[1,2]]).all()


def test_exclusions_are_exact(toy):
    raw,chrom = toy
    train,test = split.partition(raw,chrom)
    groups = split.folds(chrom)
    for key,packet in train.items():
        changed = raw.copy()
        changed[np.isin(groups,list(map(int,key)))] = [np.full(3,1.e8),np.ones(3)]
        again,other = split.partition(changed,chrom)
        for name,values in packet.items():
            np.testing.assert_array_equal(values,again[key][name])
        assert not np.array_equal(other["y"],test["y"],equal_nan=True)
    # Omitted fields must not affect the corresponding held gene's reduction.
    changed = raw.copy()
    changed[7,:,1] = [1.e14,1.e-10]
    _,other = split.partition(changed,chrom)
    assert other["omit"][1,7]==test["omit"][1,7]


@pytest.mark.parametrize("case",["low_genes","low_chrom","no_scale","negative","inf","rep","axis"])
def test_invalid_inputs(toy,case):
    raw,chrom = toy
    if case=="low_genes":
        raw[:18] = np.nan
    if case=="low_chrom":
        chrom = np.array(list("1234")*8)
    if case=="no_scale":
        raw[~np.isin(chrom,["1","5"]),1,2] = 0
    if case=="negative":
        raw[2,1,0] = -1
    if case=="inf":
        raw[2,1,0] = np.inf
    if case=="rep":
        raw = raw[:,:,:2]
    if case=="axis":
        chrom = chrom[:-1]
    with pytest.raises(ValueError):
        split.partition(raw,chrom)


def test_pinned_axes():
    axes = split.axes()
    assert set(axes)=={"genes","chromosome","fold"}
    assert len(set(axes["genes"]))==19301
    np.testing.assert_array_equal(axes["fold"],split.folds(axes["chromosome"]))
    assert split.MIN_GENES==10000 and split.MIN_CHROMOSOMES==20
    assert split.stamp()["docs/repeat_systems_hacat_split_plan.md"]==split.PLAN


@pytest.mark.parametrize("issue",["ok","redirect","partial","range","wrong_size","truncated",
                                   "trailing","encoded","changed","repeat","renamed"])
def test_transport_before_parsing(issue):
    url = "https://example.com/object.gz"
    fields = Message()
    fields["Last-Modified"] = "today"
    fields["Content-Length"] = "5"
    msg = SimpleNamespace(headers=fields,status=200,url=url,read=lambda n:b"12345")
    if issue=="redirect":
        msg.url = url+"?redirect"
    if issue=="partial":
        msg.status = 206
    if issue=="range":
        fields["Content-Range"] = "bytes 0-4/5"
    if issue=="wrong_size":
        fields.replace_header("Content-Length","4")
    if issue in ("truncated","trailing"):
        msg.read = lambda n:b"1234" if issue=="truncated" else b"123456"
    if issue=="encoded":
        fields["Content-Encoding"] = "gzip"
    if issue=="changed":
        fields.replace_header("Last-Modified","yesterday")
    if issue=="repeat":
        fields["Content-Length"] = "5"
    if issue=="renamed":
        fields["Content-Disposition"] = "attachment; filename=other.gz"
    meta = dict(size=5,modified="today")
    if issue=="ok":
        assert split.transfer(msg,url,meta)==b"12345"
    else:
        with pytest.raises(ValueError):
            split.transfer(msg,url,meta)


def test_release_is_separate_and_tamper_evident(toy,tmp_path):
    raw,chrom = toy
    genes = np.array(["gene"+str(i) for i in range(len(chrom))])
    axes = dict(genes=genes,chromosome=chrom,fold=split.folds(chrom))
    packets = {site:dict(genes=genes,values=raw,diagnostics={"secret":True}) for site in split.SITES}
    locks = {"787":"a"*64,"788":"b"*64}
    pin = split.issue(tmp_path,axes,packets,locks,synthetic=True)
    folder = tmp_path/"issued"
    report = json.loads((folder/"issued.json").read_bytes())
    assert report["locks"]==locks and report["study"]==786 and report["synthetic"]
    assert report["code"]==split.stamp() and report["plan"]==split.PLAN
    assert report["source"]==split.SOURCE and report["design"]==split.DESIGN
    assert len(report["files"])==22 and "secret" not in repr(report)
    private = tmp_path/"private/diagnostics.json"
    assert "secret" in private.read_text()
    train,test = split.partition(raw,chrom)
    for name,file in split.inventory(folder,pin,report["files"]).items():
        held = name.endswith("_test.npz")
        key = name.removesuffix(".npz").removeprefix("Nanyang").removeprefix("Emory")
        expected = axes | (test if held else train[key])
        with np.load(file) as saved:
            assert set(saved)==set(expected)
            for label,values in expected.items():
                np.testing.assert_array_equal(saved[label],values)
    (folder/"Nanyang01.npz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        split.inventory(folder,pin,["Nanyang01.npz"])


def test_locks(tmp_path):
    pins = {}
    for key in ("786","787","788"):
        path = tmp_path/key
        path.mkdir()
        (path/"frozen.sha256").write_text(key)
        pins[key] = split.digest(path/"frozen.sha256")
    roots = {key:tmp_path/key for key in pins}
    split.verify_locks(roots,pins)
    with pytest.raises(ValueError):
        split.verify_locks(roots,{"786":pins["786"]})
    for key in pins:
        with pytest.raises(ValueError):
            split.verify_locks(roots,dict(pins,**{key:"f"*64}))
