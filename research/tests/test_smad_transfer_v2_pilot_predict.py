from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_portable_model_contains_only_source_data_and_replays_all_six_primary_forecasts():
    from smad_transfer_v2_pilot_predict import predict
    root=Path(__file__).resolve().parents[1]/"results"
    with np.load(root/"smad_transfer_v2_pilot_model.npz") as model, np.load(root/"smad_transfer_v2_pilot_frozen.npz") as b:
        assert set(model.files)=={"genes","source_profiles","historical_sources","training_penalties","all_excluded_ids","donor_sha256"}
        for study in ("Uppsala","Jeong"):
            for r in range(3):
                key=study+str(r)
                rows=[dict(gene_id=str(b["genes"][i]),log2_change=float(y))
                      for i,y in zip(b[key+"_pilot"],b[key+"_measured"])]
                np.testing.assert_allclose(predict(model,rows,"pilot_huber"),b[key][list(b["methods"]).index("pilot_huber")],
                                           atol=1e-12,rtol=1e-12)
