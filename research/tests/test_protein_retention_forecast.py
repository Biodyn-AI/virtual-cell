import csv
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from protein_retention_forecast import kinetic, predict_csv


def test_elapsed_landmarks_use_actual_hours_and_preserve_missing_data():
    early=np.array([.8,.8,np.nan,np.nan])
    late=np.array([.6,np.nan,.6,np.nan])
    values=kinetic(early,late,14,1,np.full(4,.3),first_hour=4)
    np.testing.assert_allclose(values,[.6*(.6/.8),.8**6,.6**(24/14),.3])
    with pytest.raises(ValueError):kinetic(early,late,4,1,np.nan,first_hour=4)


def test_portable_predictor_without_outcome_columns(tmp_path):
    source=tmp_path/'early.csv';out=tmp_path/'forecast.csv'
    source.write_text('gene,early_old_fraction,latest_old_fraction,historical_old_fraction_24h\nA,0.8,0.6,\nB,,,\nC,,,0.55\n')
    predict_csv(source,out,4,12,1)
    with out.open() as f:rows=list(csv.DictReader(f))
    assert float(rows[0]['predicted_old_fraction_24h'])==pytest.approx(.6*(.6/.8)**1.5)
    assert rows[1]['predicted_old_fraction_24h']==''
    assert float(rows[2]['predicted_old_fraction_24h'])==.55
