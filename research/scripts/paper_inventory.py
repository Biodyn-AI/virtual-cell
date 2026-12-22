"""Trace reported tables to the frozen research tree and retain superseded versions."""

import csv
import gzip
import html
import json
import re
import subprocess
from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

BASE = "243112429d6cdfa0e682b91ee3aff43e26ab1135"
ATLAS = Path("output/performance")


def git(*args):
    return subprocess.check_output(["git", *args]).decode()


def versions(log):
    changes = defaultdict(list)
    for line in log.splitlines():
        if line.startswith("!"):
            revision = line[1:]
        elif line.startswith(":"):
            meta, path = line.split("\t", 1)
            _, _, _old, new, action = meta.split()
            changes[path].append([revision, None if action == "D" else new])
    return changes


def fields(line):
    def clean(value):
        s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
        s = re.sub(r"<br\s*/?>", " · ", s, flags=re.IGNORECASE)
        return html.unescape(
            s.replace(r"\|", "|").replace("**", "").replace(chr(96), "").strip()
        )

    return [clean(x) for x in re.split(r"(?<!\\)\|", line.strip()[1:-1])]


def audit_tables(text, tables):
    lines = text.splitlines()
    covered = set()
    for title, start, header, rows in tables:
        offset = 0 if title == "Experiment log continuation" else 2
        if offset and fields(lines[start - 1].split(r"\n")[-1]) != header:
            raise ValueError(f"Header at {start}")
        numbers = range(start, start + len(rows) + offset)
        if covered.intersection(numbers):
            raise ValueError("Overlapping table")
        covered.update(numbers)
        for i, row in enumerate(rows, start + offset):
            if len(row) != len(header) or fields(lines[i - 1]) != row:
                raise ValueError(f"Row at {i}")
    for i, line in enumerate(lines, 1):
        if line.startswith("|") and re.search(r"\d", line) and i not in covered:
            raise ValueError(f"Unexpected numeric row at {i}")
    return sum(len(t[-1]) for t in tables)


def evidence():
    snapshot = {}
    for item in git("ls-tree", "-r", "-l", "-z", BASE).split("\0"):
        if not item:
            continue
        meta, name = item.split("\t", 1)
        _mode, _kind, oid, size = meta.split()
        snapshot[name] = {"blob": oid, "bytes": int(size)}
    changes = versions(
        git(
            "-c",
            "core.quotePath=false",
            "log",
            "--format=!%H",
            "--no-abbrev",
            "--raw",
            "--no-renames",
            BASE,
        )
    )
    if {p: c[0][1] for p, c in changes.items() if c[0][1]} != {
        p: s["blob"] for p, s in snapshot.items()
    }:
        raise ValueError("History and frozen tree disagree")
    page = (ATLAS / "virtual_cell_performance.html").read_text()

    def embedded(key):
        value = re.search(
            '<script id="' + key + '" type="application/octet-stream">([^<]+)</script>',
            page,
        )[1]
        return json.loads(gzip.decompress(b64decode(value)))

    docs, tables = embedded("reports")
    curated, early = embedded("scores")
    banks = embedded("details")
    by_doc = defaultdict(list)
    for i, *table in tables:
        by_doc[i].append(table)
    if {rec[0] for rec in docs} != {
        p for p in snapshot if p.startswith("docs/") and p.endswith(".md")
    }:
        raise ValueError("Incomplete document set")
    sources = defaultdict(list)
    for i, row in enumerate(curated, 1):
        sources[row[-1]].append(i)
    for name in sources:
        snapshot[name]["score_rows"] = sources[name]
    rows = 0
    references = defaultdict(set)
    flags = []
    for i, (name, title, role, study, date, commit, count, n, excerpt) in enumerate(
        docs
    ):
        s = snapshot[name]
        text = Path(name).read_text()
        if len(by_doc[i]) != count or audit_tables(text, by_doc[i]) != n:
            raise ValueError(name)
        rows += n
        s.update(role=role, tables=count, rows=n)
        if excerpt and name not in sources:
            flags.append(name)
        for other in re.findall(r"(?<!\w)results/[a-zA-Z0-9_./-]+", text):
            path = other.rstrip(".")
            if path in snapshot:
                references[path].add(name)
    for name, links in references.items():
        snapshot[name]["explicit_mentions"] = sorted(links)
    for path, header, body in banks:
        with Path(path).open() as stream:
            it = csv.reader(stream)
            if header != next(it) or list(it) != body:
                raise ValueError(path)
        snapshot[path]["archive_comparisons"] = len(body)
    if (
        early
        != json.loads(Path("results/competitive_scorecard.json").read_text())["tasks"]
    ):
        raise ValueError("Early benchmark discrepancy")
    for area in ("docs", "results"):
        if git(
            "diff", "--name-only", BASE, "--", area, ":(exclude)" + area + "/paper_*"
        ):
            raise ValueError("History changed on disk")
    summary = {
        "base": BASE,
        "files": len(snapshot),
        "sections": Counter(k.split("/")[0] for k in snapshot),
        "unique_paths": len(changes),
        "removed_paths": len(changes) - len(snapshot),
        "preexisting_versions": sum(
            v is not None for arr in changes.values() for _, v in arr
        )
        - len(snapshot),
        "commits": len(git("rev-list", BASE).splitlines()),
        "documents": len(docs),
        "tables": len(tables),
        "table_rows": rows,
        "scores": len(curated),
        "groups": len({r[0] for r in curated}),
        "score_files": len(sources),
        "early": len(early),
        "comparison_files": len(banks),
        "comparison_rows": sum(len(b[-1]) for b in banks),
        "results_with_explicit_reference": len(references),
        "unscored_prose_candidates": flags,
        "atlas_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(ATLAS.glob("*"))
            if p.suffix in (".md", ".html")
        },
    }
    return summary, {"snapshot": snapshot, "history": changes}


if __name__ == "__main__":
    summary, record = evidence()
    path = Path("results/paper_inventory.json.gz")
    path.write_bytes(
        gzip.compress(
            json.dumps(record, separators=(",", ":"), sort_keys=True).encode(), mtime=0
        )
    )
    summary["inventory_sha256"] = sha256(path.read_bytes()).hexdigest()
    Path("results/paper_coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
