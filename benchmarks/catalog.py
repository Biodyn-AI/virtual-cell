"""Generate a stable, file-level guide to the research snapshot."""
import csv
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "Archive synthesis": ("paper_",),
    "Mechanistic systems": ("systems_",),
    "Repeat and transfer studies": ("repeat_",),
    "Organoids and pharmacotyping": ("organoid_", "fresh_organoid_"),
    "Comparative methods": ("competitive_", "superiority_"),
    "Genetic fitness": ("pancrispr_", "metabolic_essentiality"),
    "Growth and cell cycle": ("hms48_", "growth", "division", "rb_"),
    "Imaging and motion": ("live", "morphology"),
    "Isotopes and metabolism": ("citrate", "glutamine", "metabol"),
    "Molecular response": ("protein", "rna", "myc_", "erk_"),
}


def family(stem):
    for group, prefixes in FAMILIES.items():
        if stem.startswith(prefixes):
            return group
    return "Other experiments and utilities"


def rows():
    for directory in ("src/vhcell", "research/scripts", "research/tests", "research/models"):
        for path in sorted((ROOT / directory).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix==".pyc":
                continue
            stem = path.stem.removeprefix("test_")
            yield (directory, family(stem),path.relative_to(ROOT).as_posix(),
                   sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    with (ROOT / "benchmarks/catalog.tsv").open("w", encoding="utf-8", newline="") as out:
        writer=csv.writer(out,delimiter="\t",lineterminator="\n")
        writer.writerow(["collection","family","path","sha256"])
        writer.writerows(rows())
