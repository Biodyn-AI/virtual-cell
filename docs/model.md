# Relative-state simulation

The command-line example exposes the signed circuit in [systems_cell.py](../src/vhcell/systems_cell.py). This is the study 594 model. Larger generations have their own integration functions and require additional state and data. A run uses a deterministic input trajectory, an explicit signed graph and per-gene kinetic constants.

## Input format

See [circuit.json](../examples/circuit.json). Names are case-sensitive. The first time is zero, every later time must be strictly larger, and the final output must fall inside the supplied driver interval. All times are in minutes.

| JSON field | Meaning | Validation or default |
|---|---|---|
| `driver` | Rows of time, ERK drive and AKT drive | At least two finite triplets. Each signal is linearly interpolated and transformed by tanh of half its value. |
| `minutes` | Requested output times | At least two distinct times in increasing order |
| `signaling` | Directed activity edges | Triples of source, target and signed nonzero weight |
| `transcription` | Directed activity to gene edges | Unique pairs with finite nonzero weights. At least one target is required. |
| `rna_minutes` | RNA half-life per target | Positive, default 240 |
| `protein_minutes` | Protein half-life per target | Positive, default 1,440 |
| `spans` | Reference transcript spans in bases | Positive, default 16,000 |
| `demand` | Nonnegative shares of baseline translation demand | Missing genes receive zero. At least one share must be positive. |

Rows of each interaction matrix are normalized by the Euclidean norm of incoming weights. The driver fixes MAPK1 and MAPK3 to the ERK input and AKT1 and AKT2 to the AKT input. A gene represented among the signaling nodes can feed its protein change back into activity. Unsupported or duplicated fields should be checked when preparing inputs. No automatic alias mapping is performed.

## Equations and integration

For activity vector a, normalized signaling matrix S and transcription matrix T, a free node relaxes toward tanh(0.8 Sa + b). Where a node has a modeled protein, its feedback b equals one half of the log₂ relative protein abundance. Other free nodes have zero feedback. The activity relaxation time is four minutes.

The initiation target for a gene is 2 raised to the power 2 tanh(Ta). Precursor abundance relaxes toward initiation with a time constant of min(120, 2 + span / 2000). Mature RNA relaxes toward precursor abundance with rate ln(2) divided by the RNA half-life. Protein relaxes toward RNA multiplied by an allocation factor with rate ln(2) divided by the protein half-life.

The allocation factor equals the reciprocal of the larger of one and the demand-weighted mean RNA abundance, in linear units. This represents shared supply as a constraint. It does not estimate an absolute ribosome count. State updates use an exponential midpoint approximation with steps of at most one minute, including driver knots and output times. Numerical tolerances can be explored via the Python function's `max_step` argument.

## Reading the result

- `minutes` indexes the first dimension of all trajectories.
- `activity` uses the `nodes` axis and is a signed model variable.
- `precursor_log2`, `rna_log2` and `protein_log2` use the separate `genes` axis. Zero means baseline. A value of one means twice baseline.
- `allocation` is a dimensionless fraction of the unconstrained synthesis target.

The command supports the variants listed by `vhcell --help`. For example, `zero` removes both input signals, `unlimited` removes the shared allocation constraint, and `no_feedback` removes abundance feedback. These are model interventions. Their effects depend on the imposed network and kinetic assumptions.

## Python API

```python
import json
from pathlib import Path
from vhcell.cli import run

specification = json.loads(Path("examples/circuit.json").read_text())
trajectory = run(specification)
row = trajectory["minutes"].index(60)
column = trajectory["genes"].index("EARLY")
print(trajectory["rna_log2"][row][column])
```
