"""Convert checksum-verified physical fractions to anonymous isotope peak pairs."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from lxml import etree
from repeat_turnover_6to7_data import fraction, physical_sources
from repeat_turnover_external_data import digest

DEPOSIT_HASHES = (
    Path(__file__).resolve().parents[1]
    / "results/repeat_turnover_6to7_deposit_sha1.json"
)


def verify_deposit(path, sha256, sha1):
    """Check the transferred compressed bytes against both the local receipt and PRIDE's SHA-1."""
    transferred, original = hashlib.sha256(), hashlib.sha1()
    with path.open("rb") as stream:
        while block := stream.read(4 * 2**20):
            transferred.update(block)
            original.update(block)
    if transferred.hexdigest() != sha256 or original.hexdigest() != sha1:
        raise ValueError(f"Original deposit checksum mismatch for {path.name}")
    return {"sha256": sha256, "deposit_sha1": sha1}


def centroid_exception(source_sha, code, log, mzml):
    """Keep the original single empty centroid only when the complete signed run identifies it."""
    known_source = "fbbcc82711624d2ac2d3988ac8865fd6e5a7606c559a639f99167aeef8eed497"
    if source_sha != known_source or code != 1:
        raise ValueError(f"Unregistered native conversion failure for {source_sha}")
    messages = log.read_text().splitlines()
    errors = [line.split("ERROR ", 1)[1] for line in messages if "ERROR " in line]
    warnings = [line.split("WARN ", 1)[1] for line in messages if "WARN " in line]
    expected = "Failed reading mz data for scan #860 due to following exception: Error while retrieving centroid peaks for 860. Non-negative number required. (Parameter 'capacity')"
    if errors != [expected] or warnings != ["Spectrum #860 has no m/z data"]:
        raise ValueError("Unregistered vendor diagnostic")
    declared = None
    absent, scans = [], set()
    for _, node in etree.iterparse(
        str(mzml), events=("end",), tag=("{*}spectrum", "{*}spectrumList")
    ):
        if etree.QName(node).localname == "spectrumList":
            declared = int(node.get("count"))
        else:
            scan = int(node.get("id").rsplit("scan=", 1)[1])
            if scan in scans:
                raise ValueError("Repeated native MS1 scan")
            scans.add(scan)
            if int(node.get("defaultArrayLength")) == 0:
                absent.append(scan)
        node.clear()
    if declared != len(scans) or declared < 2 or absent != [860]:
        raise ValueError("Unregistered missing or truncated MS1 data")
    return {
        "source_sha256": source_sha,
        "vendor_exit": code,
        "declared_ms1_spectra": declared,
        "populated_ms1_spectra": declared - 1,
        "unavailable_native_centroid_scans": absent,
        "vendor_error": expected,
    }


def finish_stage(root, site, stage, folder, psm):
    if stage == "anonymous":
        assets = ["isotopes.consensusXML", "deposited_originals.json"]
        if site == "madrid":
            assets.append("scans.mzML")
        checks = {name: digest(folder / name) for name in assets}
        (folder / "anonymous_fraction.json").write_text(
            json.dumps({"sha256": checks}, indent=2) + "\n"
        )
    else:
        fraction(root, site, stage, folder, psm)


def verify_anonymous(folder, psm=None):
    records = json.loads((folder / "anonymous_fraction.json").read_text())["sha256"]
    for name, value in records.items():
        if digest(folder / name) != value:
            raise ValueError(f"Anonymous source changed before calibration: {name}")
    if psm is not None:
        original = json.loads((folder / "deposited_originals.json").read_text())
        if digest(psm) != original[psm.name]["sha256"]:
            raise ValueError("Anonymous search source changed before calibration")


def run(root, site, stage, replicate, index, converter, openms):
    age = "early" if stage == "early" else "late"
    folder, psm = physical_sources(root, site, stage)[replicate - 1][index - 1]
    folder.mkdir(parents=True, exist_ok=True)
    if site == "madrid":
        src = root / "source/madrid"
        original = json.loads((src / "manifest.json").read_text())[age]
        raw = folder / original["raw"]["name"]
        psm = folder / original["psm"]["name"]
    else:
        src = root / "source/heidelberg"
        group = f"{site}_{replicate}_{age}"
        original = json.loads((src / "fraction_manifest.json").read_text())[group][
            index - 1
        ]
        raw = src / group / original["raw"]["name"]
    official = json.loads(DEPOSIT_HASHES.read_text())
    source_hashes = {}
    for path in (raw, psm):
        expected = path.with_name(path.name + ".sha256").read_text().strip()
        source_hashes[path.name] = verify_deposit(path, expected, official[path.name])
    (folder / "deposited_originals.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n"
    )
    raw_input = folder / "source.raw"
    ms1 = folder / "ms1.mzML"
    peaks = folder / "isotopes.consensusXML"
    if not raw_input.exists():
        if raw.suffix == ".gz":
            temp = raw_input.with_suffix(".partial")
            with gzip.open(raw, "rb") as f, temp.open("wb") as out:
                shutil.copyfileobj(f, out, length=2**20)
            # gzip validates the deposited CRC and decompressed length while reading through EOF.
            if temp.stat().st_size != original["raw"]["bytes"]:
                raise ValueError(
                    "Decompressed RAW does not match the deposit’s registered length"
                )
            temp.replace(raw_input)
        else:
            os.link(raw, raw_input)
    if site == "madrid" and not (folder / "search.xml").exists():
        os.link(psm, folder / "search.xml")
    with (folder / "preprocess.log").open("a") as log:
        if not ms1.exists():
            levels = "1,2" if site == "madrid" else "1"
            cmd = [
                "dotnet",
                str(converter),
                f"-i={raw_input}",
                f"-o={folder}",
                "-f=1",
                f"-L={levels}",
            ]
            status = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=False
            )
            if status.returncode:
                log.flush()
                coverage = centroid_exception(
                    source_hashes[raw.name]["sha256"],
                    status.returncode,
                    folder / "preprocess.log",
                    folder / "source.mzML",
                )
                (folder / "centroid_coverage.json").write_text(
                    json.dumps(coverage, indent=2) + "\n"
                )
            (folder / "source.mzML").replace(ms1)
        if site == "madrid" and not (folder / "scans.mzML").exists():
            os.link(ms1, folder / "scans.mzML")
        if not peaks.exists():
            temp = folder / "processing.consensusXML"
            cmd = [
                str(openms / "bin/FeatureFinderMultiplex"),
                "-in",
                str(ms1),
                "-out_multiplets",
                str(temp),
                "-algorithm:labels",
                "[][Lys8,Arg10]",
                "-algorithm:charge",
                "2:4",
                "-algorithm:spectrum_type",
                "centroid",
                "-algorithm:max_nr_labelled_aas",
                "2",
                "-threads",
                "2",
            ]
            env = os.environ | {
                "OPENMS_DATA_PATH": str(openms / "share/OpenMS"),
                "OMP_NUM_THREADS": "2",
            }
            subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True
            )
            temp.replace(peaks)
    finish_stage(root, site, stage, folder, psm)


def staged_run(
    root, site, stage, replicate, index, converter, openms, scratch, *, processor=run
):
    """Use one temporary native RAW at a time for random reads; preserve all final data on the archive."""
    if stage not in ("early", "local", "anonymous"):
        raise ValueError(
            "Scratch processing is only available for early or calibration data"
        )
    age = "early" if stage == "early" else "late"
    folder, _ = physical_sources(root, site, stage)[replicate - 1][index - 1]
    folder.mkdir(parents=True, exist_ok=True)
    collection = "madrid" if site == "madrid" else "heidelberg"
    src = root / "source" / collection
    manifest = src / ("manifest.json" if site == "madrid" else "fraction_manifest.json")
    entries = json.loads(manifest.read_text())
    if site == "madrid":
        entry, base = entries[age], folder
    else:
        group = f"{site}_{replicate}_{age}"
        entry, base = entries[group][index - 1], src / group
    with TemporaryDirectory(prefix="vhcell-pulse-", dir=scratch) as temporary:
        work = Path(temporary)
        wfolder = work / folder.relative_to(root)
        wfolder.mkdir(parents=True)
        (work / manifest.relative_to(root)).symlink_to(manifest.resolve())
        if stage == "local":
            (work / f"{site}_blind.npz").symlink_to(
                (root / f"{site}_blind.npz").resolve()
            )
        for info in (entry["psm"], entry["raw"]):
            source = base / info["name"]
            dest = work / source.relative_to(root)
            shutil.copyfile(source, dest)
            dest.with_name(dest.name + ".sha256").symlink_to(
                source.with_name(source.name + ".sha256").resolve()
            )
        try:
            processor(work, site, stage, replicate, index, converter, openms)
        except Exception:
            if (wfolder / "preprocess.log").is_file():
                shutil.copyfile(
                    wfolder / "preprocess.log", folder / f"{stage}_failure.log"
                )
            raise
        names = [
            "ms1.mzML",
            "isotopes.consensusXML",
            "preprocess.log",
            "deposited_originals.json",
            "centroid_coverage.json",
        ]
        for name in names:
            if (wfolder / name).exists():
                temp = folder / (name + ".copying")
                shutil.copyfile(wfolder / name, temp)
                temp.replace(folder / name)
        if site == "madrid":
            for src_name, alias in (
                ("ms1.mzML", "scans.mzML"),
                (entry["psm"]["name"], "search.xml"),
                (entry["raw"]["name"], "source.raw"),
            ):
                if not (folder / alias).exists():
                    os.link(folder / src_name, folder / alias)
        # Expose the completion marker only after its anonymous source dependencies are durable in the archive.
        name = f"{stage}_fraction.json"
        temp = folder / (name + ".copying")
        shutil.copyfile(wfolder / name, temp)
        temp.replace(folder / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["early", "local", "anonymous"])
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=["bcell", "monocyte", "madrid"])
    p.add_argument("replicate", type=int)
    p.add_argument("fraction", type=int)
    p.add_argument("--converter", required=True, type=Path)
    p.add_argument("--openms", required=True, type=Path)
    p.add_argument(
        "--scratch",
        type=Path,
        help="Temporary per-fraction workspace for native random reads",
    )
    a = p.parse_args()
    folder, search = physical_sources(a.root, a.site, a.stage)[a.replicate - 1][
        a.fraction - 1
    ]
    folder.mkdir(parents=True, exist_ok=True)
    lockname = "early" if a.stage == "early" else "local"
    with (folder / f".{lockname}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.stage == "anonymous" and (folder / "local_fraction.json").is_file():
            raise SystemExit(0)
        if (
            a.stage == "local"
            and (folder / "anonymous_fraction.json").is_file()
            and not (folder / "local_fraction.json").is_file()
        ):
            verify_anonymous(folder, search)
            fraction(a.root, a.site, "local", folder, search)
        elif not (folder / f"{a.stage}_fraction.json").is_file():
            args = (
                a.root,
                a.site,
                a.stage,
                a.replicate,
                a.fraction,
                a.converter,
                a.openms,
            )
            if a.scratch is None:
                run(*args)
            else:
                staged_run(*args, a.scratch)
