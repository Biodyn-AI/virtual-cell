"""Reproduce the upstream deterministic SPARCED model without changing biology.

The published integrated model is built by an upstream notebook, rather than
distributed as an XML asset. We retain that notebook and its inputs, make only
documented Python-library compatibility changes, and execute through SBML export.
Changing from AMICI to libRoadRunner is a solver substitution requiring validation.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET


SPARCED_COMMIT = "c6aacb7ee7c961e1b6b21853c3360e844cc7b13d"
SPARCED_BASE = f"https://raw.githubusercontent.com/marcbirtwistle/SPARCED/{SPARCED_COMMIT}/"
INPUT_NAMES = (
    "Compartments.txt", "Species.txt", "StoicMat.txt", "Ratelaws.txt",
    "OmicsData.txt", "GeneReg.txt", "Observables.txt", "Initializer.txt",
)
# Independently obtained from this commit's official Git tree. Never infer these
# identities from a cache or regenerate them from whatever files happen to exist.
PINNED_ASSETS = {
    "input_files/Compartments.txt": (165, "f8a003ab5fb9e3962e33bae60229623d6fa60cb5"),
    "input_files/GeneReg.txt": (3126, "29c82841a4ecbfabdc00bf93208b8a836a065574"),
    "input_files/Initializer.txt": (5758, "cc3729fc36b5e4662f3585440460194774077478"),
    "input_files/Observables.txt": (197261, "64a20ef6b58bd191a94db6da328640f42a09c825"),
    "input_files/OmicsData.txt": (11375, "d543e01b5cb14e8d1c8f7723a69d431917d46753"),
    "input_files/Ratelaws.txt": (72048, "aacc765df3455557c228852d7b3b9cca91c8cd47"),
    "input_files/Species.txt": (96093, "9e4d3f858618f67aaeeee779d4e578d92f85f1ad"),
    "input_files/StoicMat.txt": (4488631, "a2809a05fc961909446edbf89c0b53d704b88aae"),
    "jupyter_notebooks/createModel_o4a.ipynb": (32351, "5ef9845ac5d4740a6f7a3d662a1ab7907d980086"),
    "jupyter_notebooks/testModel.ipynb": (98253, "ce2fd8637391a5d7e5f854f9ac5a06c136737af4"),
    "LICENSE.txt": (18093, "1f963da0d1ca40ea60730c03befcbbc6771740c3"),
}
LIGANDS = ("E", "H", "HGF", "P", "F", "I", "INS")
OBSERVABLES = ("ppERK", "ppAKT", "Mb", "pS6K", "PARP", "cPARP")


class _Compatibility(ast.NodeTransformer):
    """Translate removed library APIs while preserving mathematical expressions."""

    def __init__(self):
        self.changes = {"removed_solver_import": 0, "numpy_float_alias": 0,
                        "pandas_squeeze": 0, "pandas_positional_index": 0,
                        "numpy_ragged_ratelaws": 0, "pandas_table_inference": 0,
                        "antimony_declaration_case": 0}

    def visit_Constant(self, node):
        replacements = {"  Compartment %s; ": "  compartment %s; ",
                        "  Species ": "  species "}
        if isinstance(node.value, str) and node.value in replacements:
            self.changes["antimony_declaration_case"] += 1
            return ast.copy_location(ast.Constant(replacements[node.value]), node)
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if (any(isinstance(target, ast.Name) and target.id in {"ratelaw_sheet", "ratelaw_data"}
                for target in node.targets)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "np" and node.value.func.attr == "array"):
            # NumPy < 1.24 inferred object dtype for these unequal-length rows.
            node.value.keywords.append(ast.keyword(arg="dtype", value=ast.Name(id="object", ctx=ast.Load())))
            self.changes["numpy_ragged_ratelaws"] += 1
        return node

    def visit_Import(self, node):
        retained = [alias for alias in node.names
                    if alias.name.split(".")[0] not in {"amici", "matplotlib"}]
        self.changes["removed_solver_import"] += len(node.names) - len(retained)
        return ast.Import(names=retained) if retained else None

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "np" and node.attr == "float":
            self.changes["numpy_float_alias"] += 1
            return ast.copy_location(ast.Name(id="float", ctx=ast.Load()), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "read_csv"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "pd"):
            if any(kw.arg == "header" and isinstance(kw.value, ast.Constant)
                   and kw.value.value is None for kw in node.keywords):
                # Header rows contain strings. Whole-table inference avoids mixed
                # chunk-dependent strings/floats that turn integer "0" into "0.0".
                node.keywords.append(ast.keyword(arg="low_memory", value=ast.Constant(False)))
                self.changes["pandas_table_inference"] += 1
            squeeze = next((kw for kw in node.keywords if kw.arg == "squeeze"), None)
            if squeeze is not None:
                if not isinstance(squeeze.value, ast.Constant) or squeeze.value.value is not True:
                    raise ValueError("Unrecognized upstream pandas squeeze setting")
                node.keywords.remove(squeeze)
                self.changes["pandas_squeeze"] += 1
                return ast.copy_location(ast.Call(
                    func=ast.Attribute(value=node, attr="squeeze", ctx=ast.Load()),
                    args=[ast.Constant("columns")], keywords=[]), node)
        return node

    def visit_Subscript(self, node):
        self.generic_visit(node)
        # This upstream loop indexes a string-indexed Series by integer position.
        if (isinstance(node.value, ast.Name) and node.value.id == "cc_mrna"
                and isinstance(node.slice, ast.Name) and node.slice.id == "c"):
            node.value = ast.Attribute(value=node.value, attr="iloc", ctx=ast.Load())
            self.changes["pandas_positional_index"] += 1
        return node


def builder_source(notebook: dict) -> tuple[str, dict]:
    """Extract upstream construction through its final SBML write, excluding AMICI."""
    sources = []
    found_export = False
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = source if isinstance(source, str) else "".join(source)
        sources.append(source)
        tree = ast.parse(source)
        if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr == "writeSBML" for node in ast.walk(tree)):
            found_export = True
            break
    if not found_export:
        raise ValueError("Upstream notebook has no recognized final SBML write")
    transformer = _Compatibility()
    transformed = transformer.visit(ast.parse("\n".join(sources)))
    return ast.unparse(ast.fix_missing_locations(transformed)) + "\n", transformer.changes


def upstream_test_protocol(notebook: dict) -> dict:
    """Verify the pinned notebook's explicit integrated-model experiment.

    No undocumented equilibration or serum-starvation history is reconstructed.
    Ambiguous or changed upstream initialization must stop this dependent run.
    """
    cells = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") == "code":
            source = cell.get("source", "")
            cells.append((index, source if isinstance(source, str) else "".join(source)))
    tree = ast.parse("\n".join(source for _, source in cells))
    assignments = {target.id: node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    expected = {"STIMligs": [1.0, 0.0, 0.005, 0.0, 0.0, 0.0, 0.0],
                "STIMligs_id": list(LIGANDS), "th": 72, "fnameInput2": "SPARCEDo4a_v1"}
    for name, value in expected.items():
        if name not in assignments or ast.literal_eval(assignments[name]) != value:
            raise ValueError(f"Unrecognized upstream experiment setting: {name}")
    calls = {ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    initialization = assignments.get("spIn_o4a")
    if (initialization is None or ast.unparse(initialization) !=
            "np.array(model_module2.getModel().getInitialStates())"):
        raise ValueError("Unrecognized upstream initialization for integrated model")
    if (ast.unparse(assignments.get("th2", ast.Constant(None))) != "72 * 3600"
            or "model2.setTimepoints(np.linspace(0, th2, 1000))" not in calls
            or "model2.setInitialStates(spIn_o4a)" not in calls):
        raise ValueError("Unrecognized upstream initialization or time grid")
    if not any(isinstance(node, ast.Assign) and
               ast.unparse(node) == "spIn_o4a[species_all2.index(sp)] = STIMligs[s]"
               for node in ast.walk(tree)):
        raise ValueError("Unrecognized upstream ligand initialization")
    return {"name": "upstream_testmodel_72h", "duration_hours": 72,
            "output_points": 1000, "ligand_concentrations_nM": dict(zip(LIGANDS, expected["STIMligs"])),
            "initialization": "Generated integrated SBML initial states; only listed ligand concentrations overridden",
            "additional_preconditioning": "None in the pinned testModel.ipynb protocol",
            "source_excerpts": [{"cell_index": index, "source": source} for index, source in cells
                                if any(token in source for token in ("STIMligs =", "fnameInput2 =", "spIn_o4a ="))]}


def acquire_inputs(cache: Path) -> dict:
    """Fetch a small, pinned asset set; never clone binaries or generated histories."""
    previous_path = cache / "source_manifest.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else None
    if previous and (previous.get("repository") != "marcbirtwistle/SPARCED"
                     or previous.get("commit") != SPARCED_COMMIT):
        raise ValueError("Cached source manifest belongs to another upstream version")
    expected = {asset["path"]: asset for asset in previous["assets"]} if previous else {}
    verified_at = datetime.now(timezone.utc).isoformat()
    asset_paths = [f"input_files/{name}" for name in INPUT_NAMES]
    asset_paths += ["jupyter_notebooks/createModel_o4a.ipynb", "jupyter_notebooks/testModel.ipynb", "LICENSE.txt"]
    records = []
    for relative in asset_paths:
        target = cache / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        downloaded = not target.exists()
        expected_size, expected_blob = PINNED_ASSETS[relative]
        if downloaded:
            with urllib.request.urlopen(SPARCED_BASE + relative, timeout=60) as response:
                content = response.read(expected_size + 1)
        else:
            if target.stat().st_size != expected_size:
                raise ValueError(f"Pinned upstream size mismatch: {relative}")
            content = target.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if len(content) != expected_size or blob != expected_blob:
            raise ValueError(f"Pinned upstream input checksum mismatch: {relative}")
        if downloaded:
            temporary = target.with_suffix(target.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(target)
        digest = hashlib.sha256(content).hexdigest()
        if relative in expected and digest != expected[relative]["sha256"]:
            raise ValueError(f"Cached upstream input changed: {relative}")
        prior = expected.get(relative, {})
        timestamp_basis = prior.get("retrieval_timestamp_basis")
        timestamp = prior.get("retrieved_at_utc") if timestamp_basis else None
        if timestamp is None:
            timestamp = datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat()
            timestamp_basis = "download_file_mtime" if downloaded else "cached_file_mtime"
        records.append({"path": relative, "url": SPARCED_BASE + relative,
                        "sha256": digest, "bytes": len(content),
                        "git_blob_sha1": blob,
                        "retrieved_at_utc": timestamp, "retrieval_timestamp_basis": timestamp_basis})
    manifest = {"repository": "marcbirtwistle/SPARCED", "commit": SPARCED_COMMIT,
                "release": "v1.3.0", "license": "GPL-2.0", "assets": records,
                "verified_at_utc": verified_at}
    (cache / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_integrated_model(cache: Path) -> tuple[Path, dict]:
    """Run upstream construction in its original relative-directory layout."""
    manifest = acquire_inputs(cache)
    notebook_path = cache / "jupyter_notebooks/createModel_o4a.ipynb"
    source, changes = builder_source(json.loads(notebook_path.read_text()))
    generated_source = notebook_path.parent / "build_integrated.py"
    generated_source.write_text(source)
    previous_directory = Path.cwd()
    try:
        os.chdir(notebook_path.parent)
        exec(compile(source, str(generated_source), "exec"), {"__name__": "__main__"})
    except SystemExit as error:
        import antimony
        raise RuntimeError("Upstream construction exited: " + antimony.getLastError()) from error
    finally:
        os.chdir(previous_directory)
    model_path = notebook_path.parent / "SPARCEDo4a_v1.xml"
    if not model_path.is_file():
        raise RuntimeError("Upstream construction did not produce integrated SBML")
    manifest.update({"compatibility_changes": changes,
                     "generated_sbml_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                     "generated_builder_sha256": hashlib.sha256(source.encode()).hexdigest(),
                     "solver_substitution": "libRoadRunner CVODE instead of AMICI CVODES"})
    (cache / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return model_path, manifest


def validate_trajectory(trajectory, negative_tolerance: float = 1e-9) -> dict:
    """Audit sampled concentrations without silently clipping failed simulations."""
    values = [float(value) for row in trajectory for value in row[1:]]
    finite = bool(values) and all(math.isfinite(value) for value in values)
    minimum = min(values) if finite else None
    return {"passed": finite and minimum >= -negative_tolerance,
            "all_finite": finite, "minimum_concentration_nM": minimum,
            "negative_tolerance_nM": negative_tolerance}


def inspect_sbml_units(model_path: Path) -> dict:
    """Check declared concentration units; this is not a kinetic unit audit."""
    document = ET.parse(model_path)
    namespace = {"s": document.getroot().tag.split("}")[0][1:]}
    model = document.find("s:model", namespace)
    if model is None:
        raise ValueError("Missing SBML model")
    definitions = {definition.attrib["id"]: [dict(unit.attrib) for unit in
                   definition.findall("s:listOfUnits/s:unit", namespace)]
                   for definition in model.findall("s:listOfUnitDefinitions/s:unitDefinition", namespace)}

    def factor(identifier, kind):
        if identifier == kind:
            return 1.0
        units = definitions.get(identifier, [])
        if len(units) != 1 or units[0].get("kind") != kind:
            return None
        unit = units[0]
        if float(unit.get("exponent", 1)) != 1:
            return None
        return float(unit.get("multiplier", 1)) * 10 ** float(unit.get("scale", 0))

    compartments = {comp.attrib["id"]: dict(comp.attrib) for comp in
                    model.findall("s:listOfCompartments/s:compartment", namespace)}
    concentration_multipliers = set()
    amount_species = []
    for species in model.findall("s:listOfSpecies/s:species", namespace):
        if species.get("hasOnlySubstanceUnits", "false") == "true":
            amount_species.append(species.attrib["id"])
        substance = factor(species.get("substanceUnits", model.get("substanceUnits")), "mole")
        compartment = compartments[species.attrib["compartment"]]
        volume = factor(compartment.get("units", model.get("volumeUnits")), "litre")
        concentration_multipliers.add(substance / volume if substance is not None and volume else None)
    verified = (not amount_species and concentration_multipliers == {1e-9})
    return {"concentrations_are_nM": verified, "model_unit_attributes": dict(model.attrib),
            "time_is_seconds": factor(model.get("timeUnits"), "second") == 1.0,
            "unit_definitions": definitions, "compartments": compartments,
            "concentration_mole_per_litre_scales": sorted(concentration_multipliers, key=str),
            "amount_only_species": amount_species,
            "limitation": "Declared units checked; individual kinetic-law dimensional consistency not established"}


def convergence_error(coarse, fine, relative_scale: float = 0.005,
                      absolute_scale: float = 1e-6) -> float:
    """Maximum difference normalized by a declared numerical agreement threshold."""
    if len(coarse) != len(fine) or any(len(a) != len(b) for a, b in zip(coarse, fine)):
        raise ValueError("Convergence comparisons require matching shapes")
    if any(not math.isclose(float(a[0]), float(b[0]), rel_tol=0, abs_tol=1e-9)
           for a, b in zip(coarse, fine)):
        raise ValueError("Convergence comparisons require the same time grid")
    return max((abs(float(a) - float(b)) /
                (absolute_scale + relative_scale * max(abs(float(a)), abs(float(b))))
                for row_a, row_b in zip(coarse, fine)
                for a, b in zip(row_a[1:], row_b[1:])), default=0.0)


def simulate(model_path: Path, duration_seconds: float, points: int,
             egf_nM: float, relative_tolerance: float = 1e-7, hgf_nM: float = 0.0) -> dict:
    """Integrate the unchanged SBML; ligand values and outputs are concentrations."""
    import numpy as np
    import roadrunner

    units = inspect_sbml_units(model_path)
    if not units["concentrations_are_nM"]:
        raise ValueError(f"Cannot label upstream concentrations nM: {units}")
    if not units["time_is_seconds"]:
        raise ValueError(f"Cannot label upstream time seconds: {units}")
    model = roadrunner.RoadRunner(str(model_path))
    model.setIntegrator("cvode")
    model.integrator.relative_tolerance = relative_tolerance
    model.integrator.absolute_tolerance = 1e-12
    model.integrator.maximum_num_steps = 1_000_000
    # Use concentration selectors: bare SBML IDs in RoadRunner can denote amounts.
    for ligand in LIGANDS:
        model[f"[{ligand}]"] = {"E": egf_nM, "HGF": hgf_nM}.get(ligand, 0.0)
    species = list(model.model.getFloatingSpeciesIds())
    selection = ["time"] + [f"[{name}]" for name in species]
    trajectory = np.asarray(model.simulate(0, duration_seconds, points, selections=selection))
    columns = ["time_s"] + species
    observed = [name for name in OBSERVABLES if name in columns]
    selected = trajectory[:, [0] + [columns.index(name) for name in observed]]
    return {"trajectory": trajectory, "columns": columns,
            "selected": selected, "selected_columns": ["time_s"] + observed,
            "audit": validate_trajectory(trajectory),
            "species_count": len(species), "reaction_count": model.model.getNumReactions(),
            "solver": "libRoadRunner " + roadrunner.__version__,
            "declared_units": units,
            "relative_tolerance": relative_tolerance, "egf_nM": egf_nM, "hgf_nM": hgf_nM}
