"""Study 759. Offline synthetic serum fixtures. No download client or biological estimates."""
import gzip

import numpy as np

from scripts import systems_serum_reader as reader
from scripts import systems_serum_roster as roster


def _rng(site, stream):
    return np.random.default_rng([759, ("Trento", "Karolinska").index(site), stream])


def raw(site, n):
    """Make fake measurements in atlas order, independent of all gene metadata."""
    rng = _rng(site, 0)
    r = len(reader.REPS[site])
    # Genes span a floor, intermittent detection and high counts. A gene-specific
    # condition effect and a noisy fraction difference act on a log2 scale.
    regime = rng.random(n)
    level = rng.normal(6., 1.4, n) - 7.*(regime < .45)
    mean = np.broadcast_to(level[:, None, None, None], (n, 2, 2, r)).copy()
    mean[:, 1] += rng.normal(0., .7, (n, 1, 1))
    mean[:, :, 1] += rng.normal(0., .9, (n, 1, 1))
    mean[:, 1, 1] += rng.normal(0., .8, (n, 1))
    mean += rng.normal(0., .5, mean.shape)
    depth = rng.uniform(.65, 1.6, (2, 2, r)) * (1 if site == "Trento" else 4)
    draws = rng.poisson(np.exp2(mean)*depth)
    draws[regime < .20] = 0
    if site == "Karolinska":
        return draws
    return np.round(draws * rng.uniform(.01, .5, (n, 1, 1, 1)), 4)


def payloads(site, inventory, axis):
    """Encode exactly the published table layouts, with one permutation per site."""
    stable = {index:key for key, index in axis.stable.items()}
    n = len(axis.genes)
    order = _rng(site, 1).permutation(n)
    values = raw(site, n)[order]
    rows = []
    for j in order:
        gene, chrom = axis.genes[j], "chr"+axis.chromosome[j]
        key = stable.get(j, f"LOCAL_{j}") + (".12" if site == "Trento" else ".7")
        start = 100+500*j
        if site == "Trento":
            rows.append([gene, f"{chrom}:{start}-{start+299}", key])
        else:
            rows.append([key, chrom+";"+chrom, f"{start};{start+200}",
                         f"{start+99};{start+299}", "+;+", "200", gene])
    bodies = {}
    for url, table in inventory.items():
        labels = table["header"]
        lines = ["\t".join(labels)]
        for row, v in zip(rows, values, strict=True):
            fields = row + ["unused"]*(len(labels)-len(row))
            for slot, column in table["slots"].items():
                fields[column] = str(v[slot])
            lines.append("\t".join(fields))
        bodies[url] = gzip.compress(("\n".join(lines)+"\n").encode(), compresslevel=1, mtime=0)
    return bodies


def packets():
    """Return parsed, unaligned synthetic rows in the 752 interface for local tests only."""
    axis = roster.reference()
    return {site: reader.parse_site(site, payloads(site, inventory, axis))
            for site, inventory in reader.specification().items()}
