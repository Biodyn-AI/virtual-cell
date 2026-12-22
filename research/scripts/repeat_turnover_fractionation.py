"""Read high-confidence Mascot identifications and combine offline fractions by peptide."""

import re
from collections import Counter, defaultdict
from urllib.parse import unquote

import numpy as np
from repeat_turnover_raw_silac import K8, PROTON, R10


def target_decoy_threshold(pairs):
    # Use one top hit per spectrum. Keep target/decoy ties intact when selecting a 1% score cut.
    bins = defaultdict(Counter)
    for score, decoy in pairs:
        bins[score][decoy] += 1
    targets = decoys = 0
    threshold = float("inf")
    for score, counts in sorted(bins.items(), reverse=True):
        targets += counts[False]
        decoys += counts[True]
        if targets and (decoys + 1) / targets <= 0.01:
            threshold = score
    return threshold


def search_protocol(path):
    # Read only deposited search settings. A missing isotope or validated decoy search is an assay limitation.
    with path.open("rb") as stream:
        header = stream.read(32768).decode("latin-1")

    def field(name):
        match = re.search(r"^" + re.escape(name) + r"=([^\r\n]*)", header, re.MULTILINE)
        return match[1] if match else None

    database, mods, variable, decoy = map(field, ("DB", "MODS", "IT_MODS", "DECOY"))
    deltas = {
        str(k): v
        for k, v in re.findall(r"^delta(\d+)=([^\r\n]+)", header, re.MULTILINE)
    }
    common = {
        "database": database,
        "modifications": variable,
        "fixed_modifications": mods,
        "depositor_decoy_option": decoy,
    }
    if (
        database == "uniprothuman"
        and deltas.get("3", "").startswith("8.014199,SILAC:K+8")
        and deltas.get("4", "").startswith("10.008269,SILAC:R+10")
    ):
        return {
            **common,
            "status": "eligible",
            "search_permitted_precursor_labels": {"light": True, "heavy": True},
            "psm_channel_coverage": {"light": True, "heavy": True},
        }
    if (
        database == "SwissProt"
        and field("TAXONOMY") == "All entries"
        and not mods
        and not decoy
        and variable == "Oxidation (M)"
        and deltas == {"1": "15.994915,Oxidation (M)"}
        and field("K") == "128.094963"
        and field("R") == "156.101111"
    ):
        return {
            **common,
            "status": "unavailable_original_search",
            "reason": "Original all-species light-only search lacks the registered labeled identification and target-decoy design",
            "search_permitted_precursor_labels": {"light": True, "heavy": False},
            "psm_channel_coverage": {"light": False, "heavy": False},
        }
    raise ValueError(f"Unrecognized original search settings in {path.name}")


def mascot_psms(path):
    hits = {}
    proteins = {}
    query = {}
    labels = {}
    section = ""
    index = 0
    with path.open(encoding="latin-1") as stream:
        for line in stream:
            if line.startswith("Content-Type: application/x-Mascot; name="):
                section = line.split("name=")[1].strip().strip('"')
                if section.startswith("query"):
                    index = int(section[5:])
                    section = "query"
                continue
            if section == "masses" and line.startswith("delta"):
                key, value = line.rstrip().split("=", 1)
                labels[key[5:]] = value
            elif section == "proteins" and line.startswith('"'):
                acc = line.split('"', 2)[1]
                gene = re.search(r"\bGN=(\S+)", line)
                proteins[acc] = gene[1] if gene else ""
            elif section == "peptides" and ";" in line:
                m = re.match(r"q(\d+)_p1=(.+?);(.+)", line)
                if m:
                    fields = m[2].split(",")
                    acc = re.findall(r'"([^"\n]+)"', m[3])
                    hits[int(m[1])] = (fields, acc)
            elif section == "query":
                if line.startswith("title="):
                    match = re.search(
                        r"(?:^|,)rt:([\d.]+)", unquote(line[6:]), re.IGNORECASE
                    )
                    if match:
                        query.setdefault(index, {})["rt"] = 60 * float(match[1])
                elif line.startswith("charge="):
                    match = re.match(r"charge=(\d+)\+", line)
                    if match:
                        query.setdefault(index, {})["z"] = int(match[1])
    if (
        labels.get("3", "").split(",")[0] != str(K8)
        or abs(float(labels["4"].split(",")[0]) - R10) > 1e-5
    ):
        raise ValueError(
            "Mascot variable isotope assignments differ from the Heidelberg search"
        )
    cutoff = target_decoy_threshold(
        (float(fields[7]), all(a.startswith("DD_") for a in acc))
        for fields, acc in hits.values()
        if acc
    )
    for idx, (fields, accessions) in hits.items():
        if (
            float(fields[7]) < cutoff
            or not accessions
            or any(a.startswith("DD_") for a in accessions)
        ):
            continue
        genes = {proteins.get(a, "") for a in accessions}
        q = query.get(idx, {})
        if (
            len(genes) != 1
            or "" in genes
            or q.get("z") not in (2, 3, 4)
            or "rt" not in q
        ):
            continue
        seq = fields[4]
        shift = seq.count("K") * K8 + seq.count("R") * R10
        observed = fields[6].count("3") * K8 + fields[6].count("4") * R10
        if not shift or (observed and not np.isclose(shift, observed)):
            continue
        z = q["z"]
        light = (float(fields[1]) - observed) / z + PROTON
        yield z, light, light + shift / z, q["rt"], next(iter(genes)), seq


def physical_panel(fractions):
    peptides = defaultdict(list)
    for fraction in fractions:
        for gene, sequence, ratio in fraction["peptide_ratios"]:
            peptides[gene, sequence].append(ratio)
    genes = defaultdict(list)
    for (gene, _), measurements in peptides.items():
        genes[gene].append(np.median(measurements))
    return {
        gene: float(np.median(values))
        for gene, values in genes.items()
        if len(values) >= 2
    }
