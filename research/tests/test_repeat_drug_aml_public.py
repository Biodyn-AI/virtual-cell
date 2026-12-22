import numpy as np
import pytest
import repeat_drug_aml_public as public


def test_frozen_predictions_are_reused_only_for_identical_inputs_and_weights(
    tmp_path, monkeypatch
):
    inp = tmp_path / "inputs.npz"
    ip = tmp_path / "weights"
    dest = tmp_path / "pred.npz"
    ip.write_bytes(b"old")
    np.savez(inp, test_X=np.zeros((4, 2)))
    calls = []

    def fit(inputs, output, engine, weights):
        calls.append(1)
        np.savez_compressed(output, median=np.arange(4.0))

    monkeypatch.setattr(public, "public_predictions", fit)
    public.store_public(inp, dest, "tabdpt", ip)
    public.store_public(inp, dest, "tabdpt", ip)
    assert len(calls) == 1
    ip.write_bytes(b"other")
    with pytest.raises(ValueError, match="receipt"):
        public.store_public(inp, dest, "tabdpt", ip)
