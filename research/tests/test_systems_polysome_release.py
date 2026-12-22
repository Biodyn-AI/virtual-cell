"""Study 838. No downloads. All expressions come from existing artificial reader examples."""
import runpy

import numpy as np
import pytest

from scripts import systems_polysome_release as r


def register(root,**changes):
    # Existing source files stand in for the future model, scorer and protocol.
    cards = r.stamp()
    note = r.registration(*[{p:cards[p]} for p in (r.CODE[1],r.CODE[2],r.CODE[0])])
    note.update(changes)
    path = root/"lock.json"
    r.save(path,note)
    return path,r.sha(path)


def test_current_registration(tmp_path):
    lock,pin = register(tmp_path)
    for group in r.GROUPS:
        note = r.verify(group,lock,pin)
        assert note["study"]==838 and note["release"]==r.stamp()
        assert note["candidate"]==r.candidate.stamp() and note["secondary"]==r.secondary.stamp()


@pytest.mark.parametrize("key",["study","candidate","secondary","release","forecast","assessment","plans"])
def test_missing_or_damaged_locks(tmp_path,key):
    lock,pin = register(tmp_path,**{key:{}})
    with pytest.raises(ValueError):
        r.verify("candidate",lock,pin)


def test_group_and_signature_requirements(tmp_path):
    lock,pin = register(tmp_path,secondary=None)
    assert r.verify("candidate",lock,pin)["secondary"] is None
    for group in ("curie","stress","unknown","../candidate"):
        with pytest.raises(ValueError):
            r.verify(group,lock,pin)
    with pytest.raises(ValueError):
        r.verify("candidate",lock,"0"*64)
    alias = tmp_path/"alias.json"
    alias.symlink_to(lock)
    with pytest.raises(ValueError):
        r.verify("candidate",alias,pin)
    lock.write_text('{"study":838,"study":838}')
    with pytest.raises(ValueError):
        r.verify("candidate",lock,r.sha(lock))


@pytest.mark.parametrize("name",["../docs/unsafe","/tmp/x","a//b","missing.py"])
def test_invalid_program_paths(tmp_path,name):
    lock,pin = register(tmp_path,plans={name:"1"*64})
    with pytest.raises(ValueError):
        r.verify("candidate",lock,pin)


@pytest.mark.parametrize("n",[2,3,5])
def test_three_columns_never_expose_target(n):
    raw = np.arange(37*4*n,dtype=np.float64).reshape(37,2,2,n)
    triples = r.visible(raw)
    assert triples.shape==(n,37,3) and not np.shares_memory(raw,triples)
    for k in range(n):
        expected = np.stack((raw[:,0,0,k],raw[:,0,1,k],raw[:,1,0,k]),axis=1)
        assert np.array_equal(expected,triples[k])
        changed = raw.copy()
        changed[:,1,1] += 753
        changed[:,:,:,np.arange(n)!=k] += 329
        assert np.array_equal(r.visible(changed)[k],expected)


def offline(monkeypatch,group):
    candidate = group=="candidate"
    module = r.candidate if candidate else r.secondary
    fixtures = runpy.run_path(r.REPO/module.CODE[2])
    specs = module.specification()
    names = r.SOURCES[group]
    if candidate:
        ref = fixtures["sample_ref"](10003)
        bodies = fixtures["fixture"](specs,ref)
    else:
        ref = fixtures["reference"](10003)
        bodies = {k:fixtures["synthetic"](k,specs[k],ref.entrez) for k in names}
        for site,body in bodies.items():
            specs[site] = fixtures["rebind"](specs[site],body)
    monkeypatch.setattr(module,"specification",lambda:specs)
    monkeypatch.setattr(module,"fetch",lambda *_:pytest.fail("Unexpected network access"))
    monkeypatch.setattr(r.roster,"reference",lambda:ref)
    return bodies

def exercise(home,monkeypatch,groups):
    home = home.resolve()
    lock,pin = register(home)
    root = home/"out"
    issued = {}
    for group in groups:
        with monkeypatch.context() as mocks:
            bodies = offline(mocks,group)
            module = r.candidate if group=="candidate" else r.secondary
            source = module.read(bodies)
            digest = r.acquire(group,root,lock,pin,synthetic_fetch=bodies.__getitem__)
            directory = root/group
            report = r.receipt(directory/"issued.json",digest)
            assert report["lock"]==pin and report["group"]==group and report["synthetic"] is True
            assert set(report["private"])==set(report["visible"])=={s+".npz" for s in source}
            for site,packet in source.items():
                filename = site+".npz"
                for name in ("private","visible"):
                    assert r.sha(directory/name/filename)==report[name][filename]
                with np.load(directory/"private"/filename,allow_pickle=False) as table:
                    assert set(table.files)=={"common","raw"}
                    assert all(np.array_equal(packet[k],table[k]) for k in packet)
                with np.load(directory/"visible"/filename,allow_pickle=False) as table:
                    assert set(table.files)=={"axis","visible"}
                    assert np.array_equal(packet["common"],table["axis"])
                    expected = packet["raw"].reshape(10003,4,-1)[:,:3].transpose(2,0,1)
                    assert np.array_equal(table["visible"],expected)
            with pytest.raises(ValueError):
                r.acquire(group,root,lock,pin,synthetic_fetch=lambda _:pytest.fail("Repeated source access"))
            assert r.sha(directory/"issued.json")==digest
            issued[group] = digest
    return issued


def test_all_groups(tmp_path,monkeypatch):
    assert set(exercise(tmp_path,monkeypatch,r.GROUPS))==set(r.GROUPS)


@pytest.mark.parametrize("damage",["none","body","metadata","registration","different_pin","symlink"])
def test_retry_keeps_first_download(tmp_path,monkeypatch,damage):
    base = tmp_path.resolve()
    lock,pin = register(base)
    output = base/"output"
    bodies = offline(monkeypatch,"candidate")
    calls = []
    def fetch(site):
        calls.append(site)
        if len(calls)==2:
            raise TimeoutError
        return bodies[site]
    with pytest.raises(TimeoutError):
        r.acquire("candidate",output,lock,pin,synthetic_fetch=fetch)
    assert not (output/"candidate").exists()
    cache = output/"cache"/"candidate"/"Tohoku"
    original = r.sha(cache/"body.bin")
    if damage=="body": (cache/"body.bin").write_bytes(b"bad")
    if damage=="metadata": (cache/"source.json").write_text("{}")
    if damage=="registration": lock.write_text("{}")
    if damage=="different_pin":
        lock.write_text(lock.read_text()+" ")
        pin = r.sha(lock)
    if damage=="symlink":
        target = cache/"body.bin"
        target.rename(cache/"old")
        target.symlink_to(cache/"old")
    if damage=="none":
        r.acquire("candidate",output,lock,pin,synthetic_fetch=fetch)
        assert calls==["Tohoku","Curitiba","Curitiba"] and r.sha(cache/"body.bin")==original
    else:
        with pytest.raises(ValueError):
            r.acquire("candidate",output,lock,pin,synthetic_fetch=fetch)
        assert len(calls)==2

@pytest.mark.parametrize("fault",["column","key","dtype","coverage","negative","nan","axis","extra","missing"])
def test_check_refuses_malformed_packets(fault):
    axis = np.arange(10003,dtype=np.int64)
    ref = runpy.run_path(r.REPO/r.candidate.CODE[2])["sample_ref"](len(axis))
    packets = {site:dict(common=axis.copy(),raw=np.zeros((len(axis),2,2,n)))
               for site,n in r.GROUPS["candidate"].items()}
    item = packets["Curitiba"]
    if fault=="column": item["raw"][0,0,1,1]=1
    if fault=="key": item["other"]=axis
    if fault=="dtype": item["raw"]=item["raw"].astype(np.float32)
    if fault=="coverage": ref.chromosome=("1",)*len(axis)
    if fault=="negative": item["raw"][0,1,0,0]=-1
    if fault=="nan": item["raw"][0,1,0,0]=np.nan
    if fault=="axis": item["common"][0]=2
    if fault=="extra": packets["NCI"]=item
    if fault=="missing": del packets["CuritibaO"]
    with pytest.raises(ValueError):
        r.validate("candidate",packets,ref)


def test_unauthorized_paths_and_mixed_modes(tmp_path,monkeypatch):
    lock,pin = register(tmp_path)
    def denied(*args):
        pytest.fail("No source may be contacted")
    monkeypatch.setattr(r.candidate,"fetch",denied)
    with pytest.raises(ValueError):
        r.acquire("candidate",tmp_path.resolve()/"not_usb",lock,pin)
    with pytest.raises(ValueError):
        r.acquire("candidate",r.BASE/"not_a_synthetic_directory",lock,pin,synthetic_fetch=denied)
    with pytest.raises(ValueError):
        r.acquire("candidate",tmp_path.resolve()/"out",lock,"invalid",synthetic_fetch=denied)

def test_registration_change_after_transfer_stops_publication(tmp_path,monkeypatch):
    home = tmp_path.resolve()
    lock,pin = register(home)
    bodies = offline(monkeypatch,"curie")
    def fetch(site):
        lock.write_text("{}")
        return bodies[site]
    with pytest.raises(ValueError):
        r.acquire("curie",home/"out",lock,pin,synthetic_fetch=fetch)
    assert not (home/"out"/"curie").exists()
    assert (home/"out"/"cache"/"curie"/"Curie"/"source.json").is_file()


def test_preserve_complete_cache_and_reject_synthetic_mix(tmp_path,monkeypatch):
    home = tmp_path.resolve()
    lock,pin = register(home)
    bodies = offline(monkeypatch,"curie")
    root = home/"out"
    (root/"cache").mkdir(parents=True)
    marker = root/"cache"/"registry.json"
    r.save(marker,dict(study=838,lock=pin,synthetic=False))
    with pytest.raises(ValueError):
        r.acquire("curie",root,lock,pin,synthetic_fetch=bodies.__getitem__)
    assert not (root/"curie").exists() and not (root/"cache"/"curie").exists()


def test_broken_object_never_committed_to_cache(tmp_path,monkeypatch):
    home = tmp_path.resolve()
    lock,pin = register(home)
    bodies = offline(monkeypatch,"stress")
    root = home/"out"
    with pytest.raises(ValueError):
        r.acquire("stress",root,lock,pin,synthetic_fetch=lambda site:bodies[site][:-1])
    assert not (root/"cache"/"stress"/"NCI").exists()
    assert not (root/"stress").exists()


def test_independent_repeatable_registration():
    maps = [{p:r.stamp()[p]} for p in r.CODE]
    assert r.registration(*maps,include_secondary=False)["secondary"] is None
    assert r.registration(*maps)==r.registration(*maps)
    # A missing dependency exception occurs even when the lock file itself was re-signed.
    maps[0][r.CODE[0]] = "9"*64
    with pytest.raises(ValueError):
        r.registration(*maps)
