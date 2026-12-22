import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_e2f_transfer as assay


@pytest.mark.parametrize("series", ["GSE254479", "GSE24391", "GSE6784", "GSE53405"])
def test_e2f_lock_accepts_only_registered_complete_four_gene_arms(series):
    times = assay.GRIDS[series]
    models = {arm: {gene: {"rna_fold": [1.0] * len(times)} for gene in assay.GENES}
              for arm in assay.REGISTERED_ARMS[series]}
    prep, dose = assay.PREPARATION[series]
    forecast = dict(series=series, rna_minutes=times, bolus_nM=dose, deprivation_hours=prep, models=models)
    raw = json.dumps(forecast).encode()
    assert assay.frozen_models(raw, assay.sha(raw), series) == models
    with pytest.raises(ValueError, match="SHA"):
        assay.frozen_models(raw, "invalid hash", series)
    for mismatch in (dict(forecast, models={"selected": models["selected"]}),
                     dict(forecast, bolus_nM=dose/2), dict(forecast, rna_minutes=times[:-1])):
        invalid = json.dumps(mismatch).encode()
        with pytest.raises(ValueError):
            assay.frozen_models(invalid, assay.sha(invalid), series)
    if series in ("GSE6784", "GSE53405"):
        incomplete = dict(forecast, models={a: models[a] for a in ("selected", "e2f_cycle")})
        invalid = json.dumps(incomplete).encode()
        with pytest.raises(ValueError, match="ARMS"):
            assay.frozen_models(invalid, assay.sha(invalid), series)
    del models["e2f_cycle"]["CDK1"]
    partial = json.dumps(forecast).encode()
    with pytest.raises(ValueError, match="GENES"):
        assay.frozen_models(partial, assay.sha(partial), series)
