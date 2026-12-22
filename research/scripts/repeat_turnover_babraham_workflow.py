"""Run independent, early-only DIA identification and isotope measurement in each culture."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from repeat_turnover_babraham_dia import project
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def early_name(registry, series):
    early = registry["physical_runs"]["6"][series]
    other = {
        name
        for hours, group in registry["physical_runs"].items()
        if hours != "6"
        for name in group.values()
    }
    if early in other:
        raise ValueError("An early file also appears at a different time")
    return early


def search_config():
    return {
        "general": {
            "thread_count": 3,
            "use_gpu": False,
            "random_state": 2712,
            "transfer_step_enabled": False,
            "mbr_step_enabled": False,
            "save_figures": False,
        },
        "library_prediction": {
            "enabled": True,
            "fixed_modifications": "Carbamidomethyl@C",
            "variable_modifications": "",
            "missed_cleavages": 1,
        },
        "fdr": {"fdr": 0.01},
        "search_output": {
            "normalization_method": "none",
            "precursor_level_lfq": False,
            "peptide_level_lfq": False,
        },
    }


def prepare(root, series, converter, openms, scratch):
    registry = json.loads((root / "registration.json").read_text())
    name = early_name(registry, series)
    raw = root / "source" / name
    sidecar = raw.with_name(name + ".sha256")
    if (
        raw.stat().st_size != registry["raw"][name]["bytes"]
        or digest(raw) != sidecar.read_text().strip()
    ):
        raise ValueError("Raw early acquisition failed verification")
    folder = root / "native_early" / series
    folder.mkdir(parents=True, exist_ok=True)
    mzml = folder / (raw.stem + ".mzML")
    consensus = folder / "isotopes.consensusXML"
    with (folder / "preprocessing.log").open("a") as log:
        if not mzml.exists():
            if shutil.disk_usage(scratch).free < raw.stat().st_size * 4:
                raise OSError(
                    "Temporary storage is insufficient for the original DIA acquisition"
                )
            with tempfile.TemporaryDirectory(
                dir=scratch, prefix="babraham_6h_"
            ) as name:
                work = Path(name)
                copied = work / raw.name
                shutil.copyfile(raw, copied)
                if digest(copied) != sidecar.read_text().strip():
                    raise ValueError(
                        "Temporary DIA source differs from registered acquisition"
                    )
                subprocess.run(
                    [
                        "dotnet",
                        str(converter),
                        f"-i={copied}",
                        f"-o={work}",
                        "-f=1",
                        "-L=1,2",
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                generated = work / mzml.name
                partial = mzml.with_suffix(".partial")
                shutil.copyfile(generated, partial)
                if digest(partial) != digest(generated):
                    raise ValueError("Stored converted scan file differs")
                partial.replace(mzml)
        if not consensus.exists():
            temp = folder / "measuring.consensusXML"
            cmd = [
                str(openms / "bin/FeatureFinderMultiplex"),
                "-in",
                str(mzml),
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
            subprocess.run(
                cmd,
                check=True,
                env=os.environ
                | {
                    "OPENMS_DATA_PATH": str(openms / "share/OpenMS"),
                    "OMP_NUM_THREADS": "2",
                },
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            temp.replace(consensus)
    save_json(
        folder / "preprocessing.json",
        {
            "raw": digest(raw),
            "mzML": digest(mzml),
            "isotopes": digest(consensus),
            "converter_sha256": digest(converter),
            "pair_program_sha256": digest(openms / "bin/FeatureFinderMultiplex"),
        },
    )


def executable(runtime):
    """Resolve the deployed interpreter only when its saved dependency lock matches."""
    location = runtime / "deployment.json"
    if not location.exists():
        return runtime / "env/bin/python"
    deployed = json.loads(location.read_text())
    interpreter = Path(deployed["python"])
    if (
        not interpreter.is_absolute()
        or not interpreter.is_file()
        or digest(runtime / "alphadia.lock") != deployed["lock_sha256"]
    ):
        raise ValueError("The registered DIA runtime or dependency lock differs")
    return interpreter


def reference_library(root, series):
    if series == "A":
        return None
    folder = root / "source/predicted_library"
    receipt = folder / "receipt.json"
    if not receipt.is_file():
        return None
    source = folder / "human_reference.hdf"
    evidence = json.loads(receipt.read_text())
    if (
        evidence["origin"] != "FASTA and public PeptDeep weights"
        or evidence["native_search_inputs"] != 0
        or evidence["dataset_calibration"] is not False
        or evidence["alpha_config"] != search_config()
        or evidence["library_sha256"] != digest(source)
    ):
        raise ValueError("Unverified sequence-only prediction library")
    return source


def identify(root, series):
    registry = json.loads((root / "registration.json").read_text())
    raw = Path(early_name(registry, series))
    folder = root / "native_early" / series
    source = root / "source"
    fasta = source / "UP000005640_reviewed.fasta"
    manifest = json.loads((source / "UP000005640_reviewed.json").read_text())
    if digest(fasta) != manifest["uncompressed_sha256"]:
        raise ValueError("Reference proteome differs")
    config = folder / "alphadia.json"
    settings = search_config()
    shared = reference_library(root, series)
    if shared is not None:
        settings["library_prediction"]["enabled"] = False
    save_json(config, settings)
    mzml = folder / (raw.stem + ".mzML")
    if digest(mzml) != json.loads((folder / "preprocessing.json").read_text())["mzML"]:
        raise ValueError("Converted early spectra changed")
    out = folder / "identification"
    out.mkdir(exist_ok=True)
    if not (out / "precursors.parquet").exists():
        # Configure package caches explicitly on the scientific archive. The
        # analysis uses the published model weights and no examples from this study.
        runtime = root / "runtime"
        environment = os.environ | {
            key: str(runtime / "cache" / key)
            for key in [
                "HF_HOME",
                "NUMBA_CACHE_DIR",
                "MPLCONFIGDIR",
                "TORCH_HOME",
                "XDG_CACHE_HOME",
            ]
        }
        for key in [
            "HF_HOME",
            "NUMBA_CACHE_DIR",
            "MPLCONFIGDIR",
            "TORCH_HOME",
            "XDG_CACHE_HOME",
        ]:
            Path(environment[key]).mkdir(parents=True, exist_ok=True)
        launcher = "import sys; from peptdeep.settings import global_settings; global_settings['PEPTDEEP_HOME']=sys.argv.pop(1); from importlib.metadata import distribution; next(e for e in distribution('alphadia').entry_points if e.name=='alphadia').load()()"
        with (folder / "identification.log").open("a") as log:
            subprocess.run(
                [
                    str(executable(runtime)),
                    "-c",
                    launcher,
                    str(runtime / "peptdeep"),
                    "--config",
                    str(config),
                    "--file",
                    str(mzml),
                    "--fasta",
                    str(fasta),
                    *(["--library", str(shared)] if shared is not None else []),
                    "--output",
                    str(out),
                ],
                env=environment,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    project(root, series)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("series", choices=list("ABC"))
    cli.add_argument("stage", choices=["prepare", "identify"])
    cli.add_argument("--converter", type=Path)
    cli.add_argument("--openms", type=Path)
    cli.add_argument("--scratch", type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        if not all((args.converter, args.openms, args.scratch)):
            cli.error(
                "Native source preparation requires converter, OpenMS and scratch paths"
            )
        prepare(args.root, args.series, args.converter, args.openms, args.scratch)
    else:
        identify(args.root, args.series)
