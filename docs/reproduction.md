# Reproduction guide

## Supported checks

Start at the [installation instructions](../README.md). Run commands from the repository root in an activated CPython 3.11 environment.

| Command | What it checks | Required inputs |
|---|---|---|
| `vhcell examples/circuit.json` | Synthetic signed-circuit integration and time ordering | Local JSON |
| `python examples/paired_controls.py` | Assignment, shared-mean and measured-mass controls | Embedded example arrays |
| `python -m pytest -q` | Package interfaces and independent numerical identities | Base package and pytest |
| `python benchmarks/check.py` | Ten historical implementation test suites | Same installation, with the included research tree |
| `python benchmarks/catalog.py` | Regenerate path and digest inventory | Source checkout and standard library |

The test dependency file pins the three main packages. We tested the CPython 3.11 build with SciPy 1.16.3. On the development Mac, a SciPy 1.15.3 wheel failed to load its PROPACK extension before test collection. Python packaging tools and their transitive dependencies may differ across platforms. The optional extras `models` and `analysis` install common dependencies for selected experiments. They do not reconstruct every historical environment.

## Data and software outside the distribution

| Workload | What must be supplied |
|---|---|
| Expanded dynamics | Interaction and annotation sources, turnover measurements, assembled model inputs, matching driver series and eligible measurement axes |
| Repeated RNA | Original expression tables, panel identifiers, normalization inputs and forecast banks for GSE199800. Training includes GSE306429. |
| Blood surface proteins | Cohort-specific references and predictions for Newcastle, GSE309086, GSE279451 and GSE313642. Some comparisons require pretrained software and cached model outputs. |
| Fitness and depletion | Gene and cell-line crosswalks, assay-specific landmark and response matrices, matching held-out rosters and model receipts |
| 30-minute imaging | Image collections S-BIAD2515 and Zenodo 11282716, features and original prediction archives |
| Isotope profiles | Metabolomics Workbench ST003968 and ST004356 plus the development programs, acquisition-specific input masks and archived calibrations |
| Combination growth, study 1129 | PyTorch, pandas and the earlier grid forecasts and combination matrices used by the training scripts |
| Division, study 1132 | CatBoost and XGBoost, pilot labels and the original trajectory features and group assignments |
| Historical evidence inventory | The private project history, evaluation documents and result matrices. Git object identifiers in research scripts refer to that separate history. |

The optional `analysis` and `models` dependency groups cover selected parsers and model formats. The study-specific learning libraries above require separate installation. The public checks do not install or validate those environments. Inspect the complete import chain and the study record before choosing library versions. Older scripts can still refer to local mount points and worker aliases. Treat those names as historical run metadata. They are unnecessary for the portable commands, and some callers rely on cluster launchers outside this release.

Start with the accession metadata and check the source terms before acquiring data. Review study-specific loaders, exclusion criteria and normalization. Keep original calibration and evaluation records disjoint. Preserve participant, well, family and acquisition groupings. Confirm every expected axis and digest before interpreting differences. The same study identifier can appear under different tasks and clocks.

## Minimal analysis pattern

From a clean checkout, collect package versions with `python -m pip freeze` and record `git rev-parse HEAD`. Run the synthetic controls before introducing external files. Preserve the prediction matrix, labels, weights, masks, fit identifiers, row order and evaluation code revision in a new results directory. Document every missing input and any deviation from a historical protocol.

A script reading an already-scored result can reproduce its arithmetic even when the underlying model cannot be refitted. Distinguish this from recreating a forecast from original inputs, and distinguish both from evaluating a previously unseen cohort.
