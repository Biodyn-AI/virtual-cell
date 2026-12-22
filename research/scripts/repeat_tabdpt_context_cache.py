"""Reuse observed-context keys and values across the published TabDPT query batches."""

import hashlib

import numpy as np
import repeat_tabdpt_resident_worker as network
from scipy.special import expit


class PerSeedCache:
    def __init__(self, save, load):
        self.save = save
        self.load = load
        self.layers = []

    def record(self, attention):
        def measured(q, k, v, scale):
            index = len(self.layers)
            self.layers.append(
                (self.save((index, "k"), k), self.save((index, "v"), v), scale)
            )
            return attention(q, k, v, scale)

        return measured

    def layer(self, index):
        k, v, scale = self.layers[index]
        return self.load(k), self.load(v), scale


def query_with_context(context, query, small, linear, attention, cache):
    if len(context) != 1 or len(query) != 1 or len(cache.layers) != 32:
        raise ValueError("Expected one shared observed context and 32 original layers")
    prefix = context.shape[1]
    # The published cleaning rule only estimates moments from the labeled prefix.
    orig = np.concatenate((context[0], query[0]))
    x = network.norm(linear(network.preprocessing(orig, prefix)[prefix:], "encoder"))
    for layer in range(32):
        stem = f"transformer_encoder.{layer}."
        h = network.norm(
            x, small[stem + "attn_norm.weight"], small[stem + "attn_norm.bias"]
        )
        q = linear(h, stem + "q_proj")
        gate = expit(linear(q, stem + "q_gate"))[:, :, None]
        q = network.norm(q.reshape(-1, 8, 64), small[stem + "q_norm.weight"], rms=True)
        k, v, scale = cache.layer(layer)
        mixed = attention(q, k, v, scale) * gate
        residual = linear(mixed.reshape(-1, 512), stem + "out_proj")
        h = network.norm(
            x + residual, small[stem + "ff_norm.weight"], small[stem + "ff_norm.bias"]
        )
        u, v = np.split(linear(h, stem + "ff.up"), 2, axis=-1)
        ff = linear((expit(u) * u) * v, stem + "ff.down")
        x = x + (residual + ff)
    return linear(network.gelu(linear(x, "head.0")), "head.2")[:, None, :]


def cached_forward(original):
    calls = 0
    caches = {}

    def forecast(x, y, small, linear, attention):
        nonlocal calls
        seed = calls % 8
        calls += 1
        context = x[:, : y.shape[1]]
        digest = hashlib.sha256(context.tobytes() + y.tobytes()).hexdigest()
        if seed in caches:
            saved, cache = caches[seed]
            if digest != saved:
                raise ValueError("Received a different original context for this seed")
            return query_with_context(
                context, x[:, y.shape[1] :], small, linear, attention, cache
            )
        products = linear.__self__

        def save(key, arr):
            values = np.ascontiguousarray(arr)
            ptr = products.slot(("context", seed, key), values.nbytes)
            products.copy(ptr, values.ctypes.data, values.nbytes, 1)
            return ptr, values.shape

        def load(reference):
            ptr, shape = reference
            arr = np.empty(shape, dtype=np.float32)
            products.copy(arr.ctypes.data, ptr, arr.nbytes, 2)
            return arr

        cache = PerSeedCache(save, load)
        first = original(x, y, small, linear, cache.record(attention))
        if len(cache.layers) != 32:
            raise ValueError("Missing original transformer calibration records")
        caches[seed] = digest, cache
        return first

    return forecast


def work(packet_sha):
    import repeat_tabdpt_group_worker as grouped

    original = network.forward
    # Keep the original grouping, checksum, CUDA admission, output checks and
    # upstream seed order. The hook applies only inside this dedicated worker.
    network.forward = cached_forward(original)
    try:
        grouped.work(packet_sha)
    finally:
        network.forward = original
