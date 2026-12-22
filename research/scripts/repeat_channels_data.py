"""Read only authorized isotope channels at each acquisition stage."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from openpyxl import load_workbook

# Group related isotope responses while keeping distinct chemical pools as separate targets.
FAMILIES = {
    "sugars": {
        "hexose": "f16bp f6p g1p g6p Fru6P FruBP Fru1P Glc6P 6-PG",
        "triose": "2pg 3pg pep pyruvate lactate 2_3-PG Gly3P PEP Pyr",
        "pentose": "Rib1P P5P PRPP",
        "heptose": "Sed7P",
    },
    "TCA": {
        "citrate": "citrate aconitate Cit IsoCit",
        "dicarboxylate": "fumarate malate succinate Fum Mal Suc",
        "ketoglutarate": "a-ketoglutarate hydroxyglutarate a-KG 2-OHGLu",
    },
    "nucleotide": {
        "adenine": "adp amp atp ADP AMP ATP",
        "guanine": "GDP GMP GTP",
        "uracil": "utp udp UMP UDP UTP",
        "cytosine": "CDP CMP CTP",
    },
    "amino": {
        "glutamate": "glutamate proline Glutamate Glutamine",
        "aspartate": "aspartate Aspartate",
        "alanine": "alanine Alanine",
        "serine": "glycine serine Glycine Serine",
        "glutathione": "gsh gssg",
    },
    "other": {
        "sialic": "cmp-nana nana",
        "nucleotide_sugar": "udp-glcnac udp-glucose",
        "acetylaspartate": "naa",
        "hydroxyacid": "3h3mg",
    },
}
GROUP = {
    n: (group, sk)
    for group, skels in FAMILIES.items()
    for sk, ids in skels.items()
    for n in ids.split()
}


def assign(names):
    roles = {}
    for group in {GROUP[n][0] for n in names}:
        order = sorted(
            (n for n in names if GROUP[n][0] == group),
            key=lambda n: hashlib.sha256(
                ("carbon-panels-v1/" + n).encode()
            ).hexdigest(),
        )
        roles.update(
            {
                n: ("anchor" if len(order) > 1 and i % 2 == 0 else "held")
                for i, n in enumerate(order)
            }
        )
    return roles


def rows(source, lab):
    if lab == "Stuttgart":
        w = load_workbook(
            source / "lackner_Supplementary_Tables.xlsx", read_only=True, data_only=True
        )
        for arm, n, mass, time, value in w["Table S8"].iter_rows(
            min_row=4, max_col=5, values_only=True
        ):
            if time == "24h" and arm in {"Vehicle", "AZD8186"}:
                yield n, int(mass[2:]), [
                    "control" if arm == "Vehicle" else "treated"
                ], [value], 100.0
        w.close()
    else:
        with zipfile.ZipFile(source / "dimet_datasets_manuscript_DIMet.zip") as z:
            p = next(x for x in z.namelist() if x.endswith("/IsotopologuesProp.csv"))
            for row in csv.DictReader(io.StringIO(z.read(p).decode()), delimiter="\t"):
                n, m = row["ID"].rsplit("_m+", 1)
                for label, prefix in [("control", "T48_Cont_"), ("treated", "T48_AB_")]:
                    yield n, int(m), [label], [
                        row[prefix + str(i)] for i in (1, 2, 3)
                    ], 1.0


def read(source, lab, truth=False):
    names = {n for n, *_ in rows(source, lab)}
    roles = assign(names)
    pools = {}
    for n, m, [arm], replicates, scale in rows(source, lab):
        held_heavy = roles[n] == "held" and arm == "treated" and m > 0
        if truth != held_heavy:
            continue
        try:
            values = np.array(replicates, float) / scale
            v = (
                float(values.mean())
                if np.isfinite(values).all() and (values >= 0).all()
                else None
            )
        except (ValueError, TypeError):
            v = None
        pools.setdefault((n, arm), {})[m] = v

    def vector(channels, start=0):
        ix = sorted(channels)
        if (
            not ix
            or ix != list(range(start, max(ix) + 1))
            or any(channels[i] is None for i in ix)
        ):
            return None
        return [channels[i] for i in ix]

    out = {}
    excluded = {}
    for n in sorted(names):
        if truth:
            if roles[n] == "held":
                out[n] = vector(pools.get((n, "treated"), {}), 1)
            continue
        c = vector(pools.get((n, "control"), {}))
        t = vector(pools.get((n, "treated"), {}))
        if (
            c is None
            or t is None
            or len(c) < 3
            or not 0 <= t[0] <= 1
            or abs(sum(c) - 1) > 0.02
            or (roles[n] == "anchor" and (len(c) != len(t) or abs(sum(t) - 1) > 0.02))
        ):
            excluded[n] = (
                "incomplete channels, invalid fractions or closure outside two percentage points"
            )
            continue
        out[n] = {
            "reference": (np.array(c) / sum(c)).tolist(),
            "zero": t[0],
            "class": GROUP[n][0],
            "skeleton": GROUP[n][1],
            "role": roles[n],
        }
        if roles[n] == "anchor":
            out[n]["observed"] = t
    return {"panel": out, "excluded": excluded, "allocation": roles}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inputs", "outcomes"])
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    truth = a.stage == "outcomes"
    if truth and not (a.folder / "seal.json").exists():
        raise ValueError("Seal required")
    info = {lab: read(a.source, lab, truth) for lab in ["Stuttgart", "Bordeaux"]}
    (a.folder / (a.stage + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    for lab, v in info.items():
        print(lab, len(v["panel"]), v["excluded"])
