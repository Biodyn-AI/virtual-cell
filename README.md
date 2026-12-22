# Virtual Cell

**Human cell dynamics, perturbation models and paired prediction benchmarks**

This repository contains numerical models and evaluation code for studying how far a measurement in one biological system can predict an unobserved quantity in another. The work ranges from signed regulatory networks and transcript processing to measurements of growth, isotope composition and cell division.

The framework is modular. Some predictions come from cellular state equations, some from statistical models of measured data, and some combine the two. A result for a single endpoint only supports the procedure, inputs and setting used to produce it.

## Start with a simulation

Use CPython 3.11 in a fresh virtual environment. The example uses a small synthetic network and needs no accounts, downloads of study data or accelerator.

```bash
git clone https://github.com/Biodyn-AI/virtual-cell.git
cd virtual-cell
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt .
vhcell examples/circuit.json > trajectory.json
python -m pytest -q
python benchmarks/check.py
```

On Windows use `.venv\Scripts\activate` in a command prompt. The executable is also available as `python -m vhcell.cli`. To edit the package, install it with `python -m pip install -e ".[test]"` from the checkout.

The example uses a step in two signaling inputs followed by withdrawal. Three synthetic transcription targets illustrate a direct effect, a delayed effect through a relay and a negative effect. The JSON input specifies all edges, measurement times and kinetic parameters. Change one quantity at a time and compare the trajectories.

```bash
vhcell examples/circuit.json --mode zero > resting.json
vhcell examples/circuit.json --mode unlimited > unconstrained.json
python examples/paired_controls.py
```

At 60 minutes in the default example, the simulated RNA log₂ changes for `EARLY`, `LATE` and `REPRESSED` are approximately 0.5843, 0.1903 and −0.3240. Under zero input all changes vanish. These values test the solver on specified inputs. They are not measurements of a human cell.

## Choose a starting point

| Goal | Start here |
|---|---|
| Run a model and understand its state variables | [Input schema, equations and example](docs/model.md) |
| Follow the larger mechanistic architecture | [Module map and model generations](docs/architecture.md) |
| Test how much a measurement adds | [Paired loss functions](src/vhcell/paired.py) and [worked counterexample](examples/paired_controls.py) |
| Find a predictor, scoring program or ablation | [Benchmark guide](benchmarks/README.md) and [machine-readable file catalog](benchmarks/catalog.tsv) |
| Determine which runs require external data | [Reproduction and data access](docs/reproduction.md) |
| Extend a model or submit a correction | [Contribution and validation rules](CONTRIBUTING.md) |

## What is included

- [src/vhcell](src/vhcell) contains the importable package. The default installation supports the synthetic circuit, common numerical modules and paired controls. Other modules load specialized software only when used.
- [research](research) preserves original filenames for the larger scientific archive. It contains study implementations, specifications, fixtures and historical tests. Its own [guide](research/README.md) explains how to locate prerequisites before attempting a replay.
- [tests](tests) exercises the installed interfaces. [benchmarks/check.py](benchmarks/check.py) runs a separate, explicitly named set of scientific tests, including matrix-exponential comparisons and invariants.
- [examples](examples) holds synthetic inputs. CI exercises only the portable checks. A successful CI run is a numerical software check and carries no claim about external predictive validity.

## Reading an evaluation

First establish the input budget. Knowing the sum of six isotope channels changes the estimation problem. A cell with twenty antibody markers already measured poses a different problem from an untreated cell whose future state is unknown. A local pilot can change both the information and the fitted estimator.

Then identify the comparison. A fixed baseline, the best method selected after scoring, and a mixture tuned on test outcomes answer distinct questions. In repeat studies, compare assignment to a shared forecast as well as a random reassignment. Repeated cells, genes or time points do not supply independent laboratories.

## Release boundaries

The release is a source snapshot. It deliberately omits host orchestration, access information, private research history, raw measurements, downloaded software, pretrained weights and binary model bundles. Historical code refers to files outside the checkout. The full archived studies cannot be rebuilt from this repository alone. The [reproduction table](docs/reproduction.md) distinguishes portable, optional and archive-dependent work.

No general software license is declared for the project in this snapshot. Existing upstream notices are preserved, including the MIT attribution in the [glycolysis implementation](src/vhcell/glycolysis_minute_reference_v1.py). The availability of an acquisition script does not grant permission to redistribute its inputs. For research use only. No clinical deployment is evaluated here.

## Citation and provenance

For a specific analysis cite the repository URL, the Git commit, the study identifier and the exact implementation and evaluation files. Cite the original data and software providers independently. The [citation metadata](CITATION.cff) describes this source release. The paper and its evidence registers are maintained separately from this code release.
