# Architecture and model generations

## From biological knowledge to numerical states

The [evidence compiler](../src/vhcell/systems_regulation.py) checks directed signed relations, symbols, regulatory complexes and kinetic metadata. The [relative-state solver](../src/vhcell/systems_cell.py) builds sparse maps with separate axes for gene products and signaling activities. The [portable example](model.md) bypasses source acquisition and constructs an explicit synthetic graph.

Later models extend those assumptions. These files are a useful reading order. They are distinct formulations, and should not be chained simply because they appear next to one another.

| Process | Implementation | Additional information or state |
|---|---|---|
| Transcription | [Promoter switching](../src/vhcell/systems_promoters.py) | Regulatory drive and a promoter state |
| Protein supply | [Proteostasis](../src/vhcell/systems_proteostasis.py) | Turnover and protein constraints |
| Post-translational regulation | [Site kinetics](../src/vhcell/systems_site_kinetics.py), [integration](../src/vhcell/systems_site_cell.py) | Site activity, occupancy and feedback |
| Translation | [Transit and assembly](../src/vhcell/systems_translation_cell.py) | Age compartments and total protein |
| Transcriptional timing | [Pause and transcript travel](../src/vhcell/systems_pause.py) | Release and finite travel at gene-specific spans |
| Metabolic dynamics | [Glycolysis reference](../src/vhcell/glycolysis_minute_reference_v1.py) | Explicit rate laws and time convention |
| Reporter interpretation | [Reporter observation](../src/vhcell/reporter_observation.py) | Relationship between measured signals and modeled states |

## Boundaries between components

One set of models propagates cellular state through time. Another estimates a hidden feature using a partial measurement. A third class combines external measurements with model-derived features. No universal end-to-end entry point exists for the historical studies. The [benchmark map](../benchmarks/README.md) locates the actual procedure used to generate or evaluate a result.

Separate biological state from observed assay output when changing a component. An isoform abundance, a phosphorylated site, an antibody signal and a protein fold change can have incompatible scales and observation clocks. A changed normalization, measurement budget or reference group can change the estimand even with identical solver code.

## Evaluation controls

The [paired module](../src/vhcell/paired.py) implements transparent equal-row estimands. For squared error, random assignment within a fixed group adds the prediction variance to the error of the group mean. Hence correct assignment can beat shuffling yet lose to the mean. For compositions, replacing the positive mass while retaining relative proportions provides a control for the contribution of the measured mass. Evaluate groups separately and preserve study weights. The helper does not estimate uncertainty or implement the full historical selection protocols.
