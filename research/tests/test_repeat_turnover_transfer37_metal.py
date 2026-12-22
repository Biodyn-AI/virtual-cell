import json
from pathlib import Path

import numpy as np
import pytest
from repeat_turnover_transfer37_metal import exclusive_copy, matrix_key, parity_gate


def test_first_completed_bank_survives_and_independent_copy_stays_immutable(tmp_path):
    first, second, official = (tmp_path / s for s in ("first", "second", "official"))
    first.write_bytes(b"original")
    second.write_bytes(b"alternative")
    assert exclusive_copy(first, official)
    assert not exclusive_copy(second, official)
    assert official.read_bytes() == b"original"
    official.write_bytes(b"regenerated")
    assert first.read_bytes() == b"original"


def test_matrix_receipts_cover_every_fit_component_and_shape():
    a = np.ones((4, 2))
    y = np.ones(4)
    q = np.ones((3, 2))
    key = matrix_key(a, y, q, "small")
    assert key == matrix_key(a.copy(), y.copy(), q.copy(), "small")
    assert (
        key != matrix_key(a, y * 0.1, q, "small")
        and key != matrix_key(a[:2], y[:2], q, "small")
        and key != matrix_key(a, y, q, "large")
    )


def test_failed_parity_receipt_prevents_the_model_size(tmp_path):
    p = tmp_path / "small.json"
    p.write_text(json.dumps({"size": "small", "proof": {"passed": False}}))
    with pytest.raises(ValueError, match="parity"):
        parity_gate(p, "small", Path("unused"))
