"""Cross-check the working paper, source pointers and aggregate conclusions."""

import gzip
import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest


def report(suffix):
    return json.loads(Path(f"results/paper_{suffix}.json").read_text())


def test_complete_history_and_prose():
    meta = report("coverage")
    manifest = Path("results/paper_inventory.json.gz").read_bytes()
    assert sha256(manifest).hexdigest() == meta["inventory_sha256"]
    inventory = json.loads(gzip.decompress(manifest))
    assert len(inventory["snapshot"]) == meta["files"] == 21938
    assert sum("results/" == p[:8] for p in inventory["snapshot"]) == 8990
    assert len(inventory["history"]) == meta["unique_paths"]
    assert meta["comparison_rows"] == 110744 and meta["table_rows"] == 25923
    for name, digest in meta["atlas_sha256"].items():
        assert (
            sha256((Path("output/performance") / name).read_bytes()).hexdigest()
            == digest
        )
    prose = Path("docs/paper_prose.md").read_text()
    for path in meta["unscored_prose_candidates"]:
        assert "](" + Path(path).name + ")" in prose


def test_reversal_and_dimension():
    develop = report("development")["programs"]
    primary = report("citrate")
    assert all(v["measured"] < v["mass_adjusted"] for v in develop.values())
    assert len(develop) == 5 and len(primary) == 2
    for row in primary.values():
        loss = row["means"]
        assert loss["mass_adjusted"] < loss["measured"] < loss["free"]
        assert loss["free"] == pytest.approx(loss["total_floor"] + loss["excess"])
    live = report("live")
    for site, expected in [
        ("Colorado", [20.59, 21.76, 24.29]),
        ("Turku", [1.58, 3.83, 4.30]),
    ]:
        pilots = live[site + "/area"]["pilots"]
        gains = [pilots[n]["gain"]["gain_pct"] for n in ("1", "2", "4")]
        np.testing.assert_allclose(gains, expected, rtol=0, atol=0.005)
        assert 0 < pilots["4"]["over_local"]["gain_pct"] < 1.1
    assert all(r["gain"]["gain_pct"] < 0 for r in live["Turku/link"]["pilots"].values())


def test_evidence_weights():
    protein = report("protein")
    assert sum(x["better_donors"] for x in protein["sites"].values()) == 201
    mean = np.mean(
        [s["paired"]["gain_vs_pair_pct"]["estimate"] for s in protein["sites"].values()]
    )
    assert mean == pytest.approx(4.9712, abs=0.0001)
    assert mean == pytest.approx(
        protein["average_of_sites"]["gain_vs_pair_pct"]["estimate"]
    )
    mech = report("mechanism")
    assert all(
        ep["gain"] > 0 and ep["component_interval"][0] < 0
        for ep in mech["essentiality"]["endpoints"].values()
    )
    for axis in mech["pause"]["summary"].values():
        assert axis["direct"]["below"] == 11 and axis["direct"]["positive"] == 0


def test_package_links_and_sections():
    guide = Path("docs/paper_index.md").read_text()
    assert "paper_prose.md" in guide and "paper_protein_scope.md" in guide
    assert "paper_inventory.json.gz" in guide
    for doc in Path("docs").glob("paper_*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if link.startswith(("https:", "http:", "#", "/")):
                continue
            assert (doc.parent / unquote(link.split("#")[0])).is_file(), (doc, link)
    assert Path("output/paper/virtual_cell.pdf").read_bytes().startswith(b"%PDF")


def test_supplement_includes_every_selected_task_and_historical_path():
    from bs4 import BeautifulSoup

    html = BeautifulSoup(
        Path("output/paper/supplement.html").read_bytes(), "html.parser"
    )
    for number in range(1, 11):
        assert html.find(id=f"S{number}")
    assert len(html.select("#S9 table tbody tr")) == 100
    assert len(json.loads(html.find(id="history").string)) == 21938
    assert len(html.select("img[src^='data:image']")) == 3
    for anchor in html.select("a[href]"):
        target = anchor["href"]
        if target.startswith("#"):
            assert html.find(id=target[1:]), target
        elif not target.startswith(("https:", "http:", "/")):
            assert (Path("output/paper") / unquote(target.split("#")[0])).is_file(), (
                target
            )


def test_repeated_panel_counts_preserve_the_clock_and_comparator():
    import csv

    with Path("results/rounds1048.csv").open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["study"] in ("1068", "1070", "1071", "1072")
            and r["panel"] != "Clemson 10×"
        ]
    for group, total, wins, stable in [
        ("previous", 13, 12, 1),
        ("matched", 13, 0, 0),
        ("public", 8, 8, 8),
    ]:
        panel = [r for r in rows if r["comparison"] == group]
        assert len(panel) == total
        assert sum(float(r["gain"]) > 0 for r in panel) == wins
        assert (
            sum(min(float(r["lower"]), float(r["worst"])) > 0 for r in panel) == stable
        )


def test_new_origin_banks_replay_original_short_pilots():
    pilots = {**report("pilots_area"), **report("pilots_secondary")}
    original = report("live")
    assert set(pilots) == set(original)
    for site, study in pilots.items():
        for size in ("1", "2"):
            record = study["pilots"][size].copy()
            assert len(record.pop("bank")) == 1
            assert record == original[site]["pilots"][size]
    for site, expected in [("Colorado", 24.27), ("Turku", 2.06)]:
        assert pilots[site + "/area"]["pilots"]["late_1"]["gain"][
            "gain_pct"
        ] == pytest.approx(expected, abs=0.005)
