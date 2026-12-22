# Finding a study

The directory [catalog.tsv](catalog.tsv) records a SHA-256 digest for every package source, research script, historical test and model specification. Family labels use filename prefixes for navigation and have no statistical meaning. Run `python benchmarks/catalog.py` to regenerate the inventory. No study data are opened. For example, `grep '1130' benchmarks/catalog.tsv` finds the glucose and glutamine evaluations.

## Executable checks

`python benchmarks/check.py` runs the numerical and parsing tests in ten study suites. They cover a deliberately small, data-independent subset of the research. In particular they check the signed network against an analytic solution, site coupling, transcript transit against matrix exponentials, unforced equilibrium, translation and turnover. A pass tests implementation consistency. It cannot establish biological accuracy.

## Application map

| Scientific question | Entry points | Outcome and principal comparison |
|---|---|---|
| Can an input drive quantitative molecular changes? | [Signed dynamics](../src/vhcell/systems_cell.py), [site feedback](../src/vhcell/systems_site_cell.py), [transcript travel](../src/vhcell/systems_pause.py), [scorer](../research/scripts/systems_pause_score.py) | Absolute error in log fold changes. The model controls vary release, travel and transcript span. |
| Can a profile reveal the missing markers on a cell? | [Population forecast comparison](../research/scripts/repeat_population_retrospective.py), [distribution scoring](../research/scripts/paper_protein.py), [competitor sets](../research/scripts/paper_protein_scope.py) | Integrated squared distribution error grouped by participant. The unit of rival selection affects the result. |
| Does assignment to the right condition matter? | [Matched RNA](../research/scripts/paper_rna.py), [paired controls](../src/vhcell/paired.py) | MSE on hidden genes in the same or paired record, relative to a random or shared forecast. |
| Can fitness transfer between assays? | [Paired fitness](../research/scripts/paper_fitness.py), [mechanism](../research/scripts/paper_mechanism.py) | Within-tissue donor ordering and absolute error. Simulated biomass and average precision form a separate study. |
| Do local pilot observations help? | [Nuclear dynamics](../research/scripts/live1131_fit.py), [scores](../research/scripts/live1131_score.py), [short pilots](../research/scripts/paper_measurement.py) | Area and displacement conditional on successful links. Link forecasts use all eligible detections. |
| What does knowing the isotope total add? | [Citrate](../research/scripts/citrate1130.py), [evaluation](../research/scripts/citrate1130_trial.py) | Total variation before and after the labeled fraction is revealed. |
| Is the growth prediction transferable? | [Growth clock](../research/scripts/hms48_origin.py), [grid response](../research/scripts/growth1129.py), [division](../research/scripts/division1132.py) | Log count error, growth points and Brier scores correspond to different endpoints. |
| Does an organoid pilot transfer? | [Response ranks](../research/scripts/organoid_pharmacotyping_score.py) | Donor-conditional ranks from pilot compounds. |
| Do physiological assumptions improve electrical outcomes? | [Cardiomyocyte](../src/vhcell/cardiomyocyte.py), [coupling](../research/scripts/human_coupling_v3.py) | Repolarization error across sites and a separate calcium direction endpoint. |

See the [reproduction guide](../docs/reproduction.md) for what can run with an ordinary installation.
