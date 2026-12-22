import hashlib
import json

import pandas as pd
import pytest

from scripts import repeat_nci_surface_audit as surface


def snapshot(folder, monkeypatch, change=None):
    """Include a grid absent from the old rosters but on an old plate."""
    meta, grids = [], []
    for i, (plate, first, second, width) in enumerate([
        ("a", "1", "2", 3), ("b", "3", "4", 3), ("a", "5", "6", 3),
        ("c", "6", "5", 3), ("d", "7", "8", 5), ("e", "9", "2", 3),
    ]):
        key = dict(site="FF", experiment="study", plate=plate, line="L",
                   first=first, second=second)
        # Reverse source order and use nonconsecutive, original record IDs.
        ids = {}
        for rank in reversed(range(width**2)):
            a, b = divmod(rank, width)
            ids[a, b] = record = len(meta) * 2
            meta.append(dict(key, a=2.**a, b=2.**b, record=record, date="D",
                             lot1="one", lot2="two", au="M", bu="M", valid="Y"))
        mid = width // 2
        square = [ids[a, b] for a in range(mid-1, mid+2) for b in range(mid-1, mid+2)]
        center = square.pop(4)
        grids.append(dict(key, a=.5, b=.5, center=center, pair="/".join(sorted((first, second))),
                          date="D", new=i >= 2, newplate=i >= 3, newpair=i >= 2,
                          **{f"r{j}": r for j, r in enumerate(square)}))
    for agent in "123456789":
        for level in range(5):
            meta.append(dict(site="FF", experiment="study", plate="mono", line="L",
                             first=agent, lot1="two" if agent in "2468" else "one",
                             a=2.**level, au="M", valid="Y", date="D", record=2*len(meta)))
    rows = pd.DataFrame(meta).set_index("record", drop=False)
    grid = pd.DataFrame(grids)
    old = grid.iloc[:2].copy()
    held = grid.iloc[4:][["center", "line", "pair", "date", "experiment", "plate",
                          "first", "second"]].reset_index(drop=True)
    if change:
        change(rows, grid, old, held)
    rows.to_pickle(folder / "meta.pkl")
    grid.to_pickle(folder / "FF.pkl")
    for name, roster in [("original", old.iloc[:1]), ("original/analog", old.iloc[1:]),
                         ("held", held)]:
        (folder / name).mkdir()
        roster.to_csv(folder / name / "FF_roster.csv.gz", index=False)
    manifest = f"{surface.SOURCE}  original/source/ComboDrugGrowth_Nov2017.zip\n"
    for path in folder.rglob("*"):
        if path.is_file():
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest += f"{sha}  {path.relative_to(folder)}\n"
    (folder / "release.sha256").write_text(manifest)
    monkeypatch.setattr(surface, "RELEASE", hashlib.sha256(manifest.encode()).hexdigest())
    monkeypatch.setitem(surface.EXPECTED, "FF", (3, 1, 2))


def test_off_center_assignment_and_larger_grid(tmp_path, monkeypatch):
    snapshot(tmp_path, monkeypatch)
    report = json.loads(json.dumps(surface.audit(tmp_path, "FF")))
    assert report["training"] == 3 and report["repeated"] == 1
    assert report["held"] == 2 and report["off_center"] == 16
    assert report["old_roster"] == report["held_plates"] == 2


@pytest.mark.parametrize("filename", ["release.sha256", "meta.pkl", "FF.pkl",
                                      "held/FF_roster.csv.gz", "original/analog/FF_roster.csv.gz"])
def test_hashes_precede_pickle(tmp_path, monkeypatch, filename):
    snapshot(tmp_path, monkeypatch)
    (tmp_path / filename).write_bytes(b"changed")
    monkeypatch.setattr(pd, "read_pickle", lambda _: pytest.fail("unverified pickle"))
    with pytest.raises(ValueError, match="SHA-256"):
        surface.audit(tmp_path, "FF")


def test_source_digest_declaration_is_checked_without_the_zip(tmp_path, monkeypatch):
    snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(surface, "SOURCE", "0" * 64)
    with pytest.raises(ValueError, match="source SHA-256"):
        surface.audit(tmp_path, "FF")


@pytest.mark.parametrize("problem", [
    "mixed lot", "mixed unit", "mixed date", "dose", "swapped ranks", "newplate",
    "prior overlap", "wrong order", "missing mono", "record alias", "repeat",
])
def test_inconsistent_signed_metadata_fails(tmp_path, monkeypatch, problem):
    def corrupt(rows, grid, old, held):
        if problem.startswith("mixed"):
            field = {"mixed lot": "lot1", "mixed unit": "bu", "mixed date": "date"}[problem]
            rows.loc[grid.loc[2, "r0"], field] = "changed"
        elif problem == "dose":
            rows.loc[grid.loc[5, "r0"], "a"] = 2.
        elif problem == "swapped ranks":
            grid.loc[5, ["r0", "r1"]] = grid.loc[5, ["r1", "r0"]].to_numpy()
        elif problem == "newplate":
            grid.loc[2, "newplate"] = True
        elif problem == "prior overlap":
            old.loc[1, "r4"] = grid.loc[4, "r0"]
        elif problem == "wrong order":
            held.iloc[:] = held.iloc[::-1].to_numpy()
        elif problem == "missing mono":
            rows.drop(rows.index[(rows["first"] == "7") & rows["second"].isna()], inplace=True)
        elif problem == "record alias":
            rows.loc[grid.loc[1, "center"], "record"] = grid.loc[5, "r0"]
        elif problem == "repeat":
            held.loc[0] = grid.loc[3, held.columns]

    snapshot(tmp_path, monkeypatch, corrupt)
    with pytest.raises(ValueError):
        surface.audit(tmp_path, "FF")
