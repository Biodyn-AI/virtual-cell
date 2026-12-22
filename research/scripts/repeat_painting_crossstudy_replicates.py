"""Supply recorded U2OS physical group identities to the unchanged four-replicate comparator."""

import argparse
from pathlib import Path
import re
import numpy as np
from repeat_painting_eu_replicates import predict


def physical_roles(site, plates, published_groups):
    if len(plates) != len(set(plates)) or len(plates) != len(published_groups):
        raise ValueError("Invalid physical plate identifiers")
    if site == "31":
        parsed = [re.fullmatch(r"(B[0-9]+)_(R[1-4])", str(plate)) for plate in plates]
        if not all(parsed) or any(t[2] != r for t, r in zip(parsed, published_groups)):
            raise ValueError("Unexpected FMP library/replicate designation")
        return np.asarray(plates), np.asarray(published_groups)
    if site != "32":
        raise ValueError("Unsupported external U2OS receiver")
    # Broad's public plate-map strings sometimes contain punctuation. Encode
    # their equality relation, while preserving the original physical index.
    codes = {p: i for i, p in enumerate(sorted(set(published_groups)))}
    alias = np.array(
        [f"Broad_M{codes[m]}_P{i}" for i, m in enumerate(published_groups)]
    )
    return alias, np.full(len(plates), "unreported")


def external(z):
    # The frozen model's donor slot is named profile21. Its scientific value
    # here is JUMP source 2, the mandated donor for both external receivers.
    archives = {**z, "profile21": z["profile2"]}
    for site in ("31", "32"):
        archives["plates" + site], archives["batches" + site] = physical_roles(
            site, z["plates" + site], z["batches" + site]
        )
    return predict(archives, [31, 32])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with np.load(a.input) as z:
        issued = external(z)
    with a.output.open("xb") as f:
        np.savez_compressed(f, **issued)
