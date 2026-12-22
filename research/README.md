# Research workspace

This is a fixed source snapshot for study-level inspection. Original module names and internal import conventions are preserved beneath this directory. The relative package location moved to the repository's [src](../src) directory. Install the package first, then use this directory as the working directory for modules that import `scripts`. For example, `python -c "from scripts import systems_architecture"` imports the annotation parser.

| Collection | Contents |
|---|---|
| [scripts](scripts) | 4,390 original study files, including 4,275 Python files. Contains estimation, scoring, data checks, acquisition, numerical audits and reporting. |
| [tests](tests) | 3,313 archived test and fixture files. Many expect locally acquired inputs or an original working tree. |
| [models](models) | 295 text specifications and coverage records. Some are draft hypotheses, with no fitted parameters or observed outcomes. |

The full experiment history was accumulated across many revisions. Some scripts verify exact file digests, commit IDs, solver versions, platform properties or a particular working directory. Such checks can fail outside the original environment. Do not remove them to obtain a passing replay. The checked-in text specifications are not an execution manifest for the entire tree.

The public snapshot omits 93 machine-specific orchestration files and nine binary assets. A workflow calling a missing orchestrator requires a separate job launcher. No access credentials, historical model service accounts or pre-existing acquisition directories are supplied. Do not run every script in bulk. Some scripts perform network acquisition, write data or expect a cluster job environment. Inspect the inputs and destination before choosing a study.

Use the [catalog](../benchmarks/catalog.tsv) for file-level checksums and the [benchmark guide](../benchmarks/README.md) for study entry points.
