"""Measure old light lysine from the original Padova precursor areas with gene-scoped access."""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_colorado_measure import mapping
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def precursor_fraction(sequence, rows):
    """Match the physical six-carbon isotope separation for this charge and backbone."""
    if len(rows) != 2 or not sequence.count("K"):
        return None
    (light_id, lo, z, old), (heavy_id, hi, charge, new) = sorted(
        rows, key=lambda x: x[1]
    )
    if not z or charge != z or light_id == heavy_id or old is None or new is None:
        return None
    if not (old > 0 and new > 0 and np.isfinite(old + new) and np.isfinite(lo + hi)):
        return None
    shift = 6.020129 * sequence.count("K") / z
    # The paper specifies 10 ppm precursor accuracy per precursor. Compare both
    # physical masses; neither a named channel nor a missing peak is an isotope ratio.
    if abs(hi - lo - shift) > (hi + lo) * 1e-5:
        return None
    return old / (old + new), old, new


def native_rank(db):
    return "SearchEngineRank" in {
        r[1] for r in db.execute("PRAGMA table_info(Peptides)")
    }


def ranked_peptides(db):
    columns = "PeptideID,ProcessingNodeNumber,SpectrumID,Sequence"
    if native_rank(db):
        return f"SELECT {columns} FROM Peptides WHERE ConfidenceLevel=3 AND SearchEngineRank=1"
    main = list(
        db.execute(
            "SELECT ProcessingNodeID,ScoreID FROM ProcessingNodeScores WHERE IsMainScore=1 AND ScoreName='IonScore'"
        )
    )
    if len(main) != 1:
        raise ValueError("Older native schema lacks a unique primary Mascot ion score")
    origin, metric = map(int, main[0])
    # Make the ranking over every reported candidate, including candidates that fail
    # confidence. A missing score or an unresolved top tie rejects the whole spectrum.
    return f"""
        WITH scored AS (
            SELECT p.*,s.ScoreValue AS v
            FROM Peptides p LEFT JOIN PeptideScores s
            ON p.PeptideID=s.PeptideID AND p.ProcessingNodeNumber=s.ProcessingNodeNumber
            AND s.ProcessingNodeID={origin} AND s.ScoreID={metric}
        ), ranked AS (
            SELECT *, RANK() OVER (PARTITION BY ProcessingNodeNumber,SpectrumID ORDER BY v DESC) AS position,
            COUNT(*) OVER (PARTITION BY ProcessingNodeNumber,SpectrumID,v) AS ties,
            COUNT(*) OVER (PARTITION BY ProcessingNodeNumber,SpectrumID) -
            COUNT(v) OVER (PARTITION BY ProcessingNodeNumber,SpectrumID) AS missing
            FROM scored
        )
        SELECT {columns} FROM ranked WHERE position=1 AND ties=1 AND missing=0 AND ConfidenceLevel=3
    """


def quantify(db, gene_map, allowed):
    annotations = defaultdict(set)
    for protein, description in db.execute(
        "SELECT ProteinID,Description FROM ProteinAnnotations"
    ):
        access = re.search(r"(?:sp|tr)\|([^|]+)\|", description or "")
        annotations[protein].add(
            gene_map.get(access[1].split("-")[0]) if access else None
        )
    # These first two queries project peptide identities only. All candidates of an
    # ambiguous spectrum/precursor remain visible when deciding biochemical identity.
    peptide_genes = defaultdict(set)
    spectra = defaultdict(set)
    for spectrum, sequence, protein in db.execute(f"""
        SELECT p.SpectrumID,p.Sequence,pp.ProteinID
        FROM ({ranked_peptides(db)}) p JOIN PeptidesProteins pp
        ON p.PeptideID=pp.PeptideID AND p.ProcessingNodeNumber=pp.ProcessingNodeNumber
    """):
        peptide_genes[sequence].update(annotations.get(protein, {None}))
        spectra[spectrum].add(sequence)
    identities = defaultdict(set)
    for quan, spectrum in db.execute(
        "SELECT QuanResultID, SearchSpectrumID FROM PrecursorIonQuanResultsSearchSpectra"
    ):
        for seq in spectra.get(spectrum, ()):
            for gene in peptide_genes[seq]:
                identities[quan].add((gene, seq))
    keys = {}
    for quan, candidates in identities.items():
        if len(candidates) == 1:
            gene, seq = next(iter(candidates))
            if gene and (allowed is None or gene in allowed):
                keys[quan] = (gene, seq)

    # Bind admissible quantification IDs in SQLite before retrieving any area.
    # Joining multiple search spectra to one isotope pair must give that pair one vote.
    db.execute("CREATE TEMP TABLE authorised_precursors (id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO authorised_precursors VALUES (?)", ((q,) for q in keys))
    observations = defaultdict(list)
    for q, channel, mass, charge, area in db.execute("""
        SELECT p.QuanResultID,p.QuanChannelID,p.Mass,p.Charge,p.Area
        FROM PrecursorIonQuanResults p JOIN authorised_precursors a ON p.QuanResultID=a.id
    """):
        observations[q].append((channel, mass, charge, area))
    db.execute("DROP TABLE authorised_precursors")
    values = defaultdict(list)
    for q, records in observations.items():
        gene, sequence = keys[q]
        measured = precursor_fraction(sequence, records)
        if measured:
            values[gene, sequence].append(measured)
    ordered = sorted(values)
    medians = np.array([np.median(values[k], axis=0) for k in ordered]).reshape((-1, 3))
    return {
        "gene": np.array([g for g, _ in ordered], dtype=str),
        "sequence": np.array([s for _, s in ordered], dtype=str),
        "old": medians[:, 0],
        "old_intensity": medians[:, 1],
        "new_intensity": medians[:, 2],
        "quantifications": np.array([len(values[k]) for k in ordered], dtype=int),
    }


def registered(root, stage):
    frozen = (
        Path(__file__).resolve().parents[1]
        / "results/repeat_turnover_6to75_registration.json"
    )
    registry = json.loads(frozen.read_text())["sources"]["padova"]
    if (
        digest(root / "registered_samples.json")
        != registry["registered_samples_sha256"]
    ):
        raise ValueError("Registered donor/acquisition list has changed")
    if stage not in ("early", "calibration", "held"):
        raise ValueError("Unknown Padova stage")
    hour = 7.5 if stage == "early" else 24
    return sorted(
        (r for r in registry["native_msf"] if r["early"] == hour),
        key=lambda r: int(r["subject"]),
    )


def physical(root, study, stage, subject, gene_path):
    from repeat_turnover_multichemistry_data import permitted_genes

    records = registered(root, stage)
    rec = next(row for row in records if row["subject"] == subject)
    allowed = permitted_genes(study, "padova", stage)
    path = root / "source" / rec["name"]
    with path.open("rb") as source:
        depositor_sha1 = hashlib.file_digest(source, "sha1").hexdigest()
    if path.stat().st_size != rec["bytes"] or depositor_sha1 != rec["sha1"]:
        raise ValueError(f"Native Padova sample differs from PRIDE: {path.name}")
    qt = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    qt.execute("PRAGMA temp_store=MEMORY")
    try:
        kept = qt.execute(
            "SELECT COUNT(*) FROM (" + ranked_peptides(qt) + ")"
        ).fetchone()[0]
        all_high = qt.execute(
            "SELECT COUNT(*) FROM Peptides WHERE ConfidenceLevel=3"
        ).fetchone()[0]
        schema = {
            "search_engine_rank": "native"
            if native_rank(qt)
            else "unique_maximum_mascot_ion_score",
            "software": qt.execute(
                "SELECT SoftwareVersion FROM SchemaInfo ORDER BY Version DESC LIMIT 1"
            ).fetchone()[0],
            "high_confidence_psms": int(all_high),
            "rank_one_high_confidence_psms": int(kept),
            "high_confidence_psms_rejected_by_rank": int(all_high - kept),
        }
        cols = quantify(qt, mapping(gene_path), allowed)
    finally:
        qt.close()
    out = root / stage / ("cell" + subject + ".npz")
    save_npz(out, cols)
    save_json(out.with_name(out.stem + "_rank.json"), schema)
    save_json(
        out.with_suffix(".json"),
        {
            "donor": "cell" + subject,
            "stage": stage,
            "source": path.name,
            "pride_sha1": depositor_sha1,
            "genes": len(set(cols["gene"])),
            "backbones": len(cols["old"]),
            "paired_precursors": int(cols["quantifications"].sum()),
            "median_fraction": float(np.median(cols["old"]))
            if len(cols["old"])
            else None,
            "quantified_sha256": digest(out),
            "gene_map_sha256": digest(gene_path),
        },
    )


def assemble(root, stage):
    donors = ["cell" + row["subject"] for row in registered(root, stage)]
    summaries = []
    for label in donors:
        with np.load(root / stage / f"{label}.npz") as source:
            frame = pd.DataFrame({k: source[k] for k in source.files})
        if frame.duplicated(["gene", "sequence"]).any():
            raise ValueError(f"Duplicate measured peptide in {label}")
        summaries.append(
            frame.groupby("gene").agg(
                old=("old", "median"),
                peptides=("sequence", "count"),
                old_intensity=("old_intensity", "median"),
                new_intensity=("new_intensity", "median"),
            )
        )
    genes = np.array(sorted(set().union(*(s.index for s in summaries))))
    cols = {
        "gene": genes,
        "physical": np.array(donors),
        "hours": np.full(len(genes), 7.5 if stage == "early" else 24.0),
    }
    for k in ("old", "peptides", "old_intensity", "new_intensity"):
        cols[k] = np.column_stack(
            [
                s[k].reindex(genes, fill_value=0 if k == "peptides" else np.nan)
                for s in summaries
            ]
        )
    cols["old_unbounded"] = cols["old"].copy()
    save_npz(root / f"padova_{stage}.npz", cols)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("stage", choices=["early", "calibration", "held"])
    cli.add_argument("--subject")
    cli.add_argument("--gene-map", type=Path)
    a = cli.parse_args()
    if a.subject:
        physical(a.root, a.study, a.stage, a.subject, a.gene_map)
    else:
        assemble(a.root, a.stage)
