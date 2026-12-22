import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_predict import group_physical, read_measurements, predict


def example():
    return pd.DataFrame(
        {
            "site": ["source"] * 4,
            "plate": ["p"] * 4,
            "line": ["L"] * 4,
            "drug": ["D"] * 4,
            "dose": [0.0, 0.0, 1.0, 1.0],
            "well": ["a", "a", "b", "b"],
            "acquisition": ["1", "2", "1", "2"],
            "count24": [100, 120, 110, 118],
            "count48": [140, 160, 119, 129],
        }
    )


def test_group_counts_preserve_repeated_wells_from_distinct_acquisitions():
    grouped = group_physical(example())
    assert grouped["replicates"].tolist() == [2, 2]
    np.testing.assert_array_equal(grouped.count48, [150, 124])
    with pytest.raises(ValueError, match="physical"):
        group_physical(pd.concat([example(), example().iloc[:1]]))
    for field in ("count24", "count48", "dose"):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            group_physical(example().assign(**{field: [2, 3, np.inf, -1]}))


def test_reader_rejects_later_counts_and_preserves_leading_zero_well_identifiers(
    tmp_path,
):
    p = tmp_path / "measured.csv"
    example().assign(well=["01", "01", "1", "1"]).to_csv(p, index=False)
    assert set(read_measurements(p).well) == {"01", "1"}
    example().assign(count72=0).to_csv(p, index=False)
    with pytest.raises(ValueError, match="future"):
        read_measurements(p)


def test_receiving_keys_cannot_merge_with_historical_wells():
    rows = []
    for j in range(18):
        source = example().assign(
            dose=[0, 0, j + 1, j + 1],
            plate=f"p{j}",
            count24=[100, 110, 140 + j, 165 + j],
            count48=[115, 125, 155 + j, 170 + j],
        )
        block = group_physical(source).assign(count72=[128, 168 - j], scored=2)
        rows.append(block)
    history = pd.concat(rows, ignore_index=True)
    first = predict(example().assign(plate="p0"), history)
    second = predict(example().assign(site="new", plate="p0"), history)
    np.testing.assert_array_equal(
        first.forecast_log2_change, second.forecast_log2_change
    )
    np.testing.assert_allclose(
        (first.count48 + 1) * np.exp2(first.forecast_log2_change) - 1,
        first.forecast_count72,
    )
