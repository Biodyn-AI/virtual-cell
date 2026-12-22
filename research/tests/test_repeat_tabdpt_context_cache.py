import numpy as np
from repeat_tabdpt_context_cache import PerSeedCache, query_with_context
from repeat_tabdpt_resident_worker import attention_cpu, forward


def test_repeated_context_caches_all_layers_and_accepts_a_short_final_batch():
    rng = np.random.default_rng(42)
    ctx = rng.normal(size=(1, 5, 128)).astype("f4")
    ys = rng.normal(size=(1, 5)).astype("f4")
    q = rng.normal(size=(1, 4, 128)).astype("f4")
    short = rng.normal(size=(1, 2, 128)).astype("f4")
    small = {"thinking_embed": np.zeros((2, 512), "f4")}
    for layer in range(32):
        stem = f"transformer_encoder.{layer}."
        for norm in ["attn_norm", "ff_norm"]:
            small[stem + norm + ".weight"] = np.ones(512, "f4")
            small[stem + norm + ".bias"] = np.zeros(512, "f4")
        for norm in ["k_norm", "q_norm"]:
            small[stem + norm + ".weight"] = np.ones(64, "f4")
        for term, value in (("max_len_f", 4096), ("kappa", 0.05), ("n0", 10)):
            small[stem + term] = np.float32(value)

    def linear(x, layer):
        if layer.endswith("q_gate"):
            return x[:, :8] * 0.01
        if layer.endswith("ff.up"):
            return np.concatenate([x, x], axis=1) * 0.03
        if layer.endswith(("ff.down", "out_proj")):
            return x * 0.02
        if layer == "encoder":
            return np.tile(x, (1, 4))
        if layer.startswith("reg_y_encoders"):
            return np.tile(x, (1, 512))[:, :512]
        if layer.endswith("v_proj"):
            return (x[:, :512] + x[:, 512:]) * 0.5
        return x

    cache = PerSeedCache(lambda key, arr: arr.copy(), lambda arr: arr)
    x = np.concatenate((ctx, q), axis=1)
    first = forward(x, ys, small, linear, cache.record(attention_cpu))
    np.testing.assert_array_equal(first, forward(x, ys, small, linear))
    assert len(cache.layers) == 32
    expected = forward(np.concatenate((ctx, short), axis=1), ys, small, linear)
    got = query_with_context(ctx, short, small, linear, attention_cpu, cache)
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)
