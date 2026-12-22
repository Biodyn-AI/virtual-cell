"""Measure optional early old/new MS1 isotope envelopes independently of pair detection."""

import base64
import bisect
import zlib
from collections import defaultdict

import numpy as np
from lxml import etree


def surveys(mzml):
    for _, s in etree.iterparse(str(mzml), events=("end",), tag="{*}spectrum"):
        params = {c.get("accession"): c for c in s.iter("{*}cvParam")}
        if params["MS:1000511"].get("value") != "1":
            s.clear()
            continue
        clock = params["MS:1000016"]
        ts = float(clock.get("value"))
        unit = clock.get("unitName")
        if unit not in ("minute", "second"):
            raise ValueError("Unrecognized scan time unit")
        arrays = {}
        for item in s.iter("{*}binaryDataArray"):
            ids = {v.get("accession") for v in item.iter("{*}cvParam")}
            field = (
                "mz"
                if "MS:1000514" in ids
                else "intensity"
                if "MS:1000515" in ids
                else None
            )
            if field is None:
                continue
            dtype = (
                "<f8" if "MS:1000523" in ids else "<f4" if "MS:1000521" in ids else None
            )
            if dtype is None:
                raise ValueError("Unrecognized MS1 binary precision")
            contents = base64.b64decode(item.find("{*}binary").text or "")
            if "MS:1000574" in ids:
                contents = zlib.decompress(contents)
            arrays[field] = np.frombuffer(contents, dtype=dtype)
        yield ts * (60 if unit == "minute" else 1), arrays["mz"], arrays["intensity"]
        s.clear()


def summarize(peptides):
    by_gene = defaultdict(list)
    for (gene, _), measurements in peptides.items():
        vals = np.asarray(measurements)
        by_gene[gene].append(np.max(vals, axis=0))
    graph = {}
    for gene, rows in by_gene.items():
        vals = np.asarray(rows)
        m = {"searched_peptides": len(rows)}
        for j, label in enumerate(("old", "new")):
            v = vals[:, j]
            accepted = v[v > 0]
            m[label + "_peptides"] = len(accepted)
            m[label + "_intensity"] = (
                float(np.median(accepted)) if len(accepted) else None
            )
        graph[gene] = m
    return graph


def read_channels(psms, scans, *, old_is_heavy, retain_peptides=False):
    psms = sorted(psms, key=lambda v: v[3])
    rt = [v[3] for v in psms]
    envelope = np.array(
        [[l, l + 1.003354835 / z, h, h + 1.003354835 / z] for z, l, h, *_ in psms]
    )
    counts = np.zeros((len(rt), 2), int)
    maxima = np.zeros((len(rt), 2))
    for ts, mz, intensity in scans:
        a = bisect.bisect_left(rt, ts - 12)
        b = bisect.bisect_right(rt, ts + 12)
        if a == b or not len(mz):
            continue
        target = envelope[a:b]
        upper = np.minimum(np.searchsorted(mz, target), len(mz) - 1)
        lower = np.maximum(upper - 1, 0)
        best = np.where(
            np.abs(mz[upper] - target) < np.abs(mz[lower] - target), upper, lower
        )
        peak = np.where(
            np.abs(mz[best] - target) <= target * 1e-5, intensity[best], 0.0
        )
        mono, one = peak[:, ::2], peak[:, 1::2]
        passed = (
            (mono >= 1000) & (one >= 1000) & (one >= 0.05 * mono) & (one <= 5 * mono)
        )
        counts[a:b] += passed
        maxima[a:b] = np.maximum(maxima[a:b], np.where(passed, mono + one, 0.0))
    maxima[counts < 3] = 0
    if old_is_heavy:
        maxima = maxima[:, ::-1]
    peptides = defaultdict(list)
    for idx, (_, _, _, _, gene, seq) in enumerate(psms):
        peptides[gene, seq].append(maxima[idx])
    if retain_peptides:
        return [[g, s, *np.max(v, axis=0).tolist()] for (g, s), v in peptides.items()]
    return summarize(peptides)
