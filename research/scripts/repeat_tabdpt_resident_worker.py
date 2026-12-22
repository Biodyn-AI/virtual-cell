"""Native FP32 TabDPT 1.3 regression using its original checkpoint and CUDA cuBLAS."""

import ctypes as c
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import erf, expit

PINNED = "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb"
PUBLICATION = "https://huggingface.co/Layer6/TabDPT/resolve/a5ca6e01c0fa09ec68c73e958e5199d1932abb3a/tabdpt1_3.safetensors?download=true&full=1"


def norm(x, weight=None, bias=None, rms=False):
    a = x if rms else x - x.mean(axis=-1, keepdims=True)
    variance = (a * a).mean(axis=-1, keepdims=True)
    y = a / np.sqrt(variance + np.float32(1e-8 if rms else 1e-5))
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y


def gelu(x):
    return x * np.float32(0.5) * (1 + erf(x * np.float32(1 / np.sqrt(2.0))))


def moments(x, mask):
    total = mask.sum(axis=0, keepdims=True).astype("f4")
    mean = np.where(mask, x, 0).sum(axis=0, keepdims=True) / total
    diff = np.where(mask, mean - x, 0)
    return mean, np.sqrt((diff * diff).sum(axis=0, keepdims=True) / (total - 1))


def preprocessing(x, context):
    def clip(x):
        known = x[:context]
        mask = ~np.isnan(known)
        mean, sd = moments(known, mask)
        valid = mask & (np.abs(known - mean) <= 8 * sd)
        _, sd = moments(known, valid)
        return np.clip(x, mean - 8 * sd, mean + 8 * sd)

    with np.errstate(divide="ignore", invalid="ignore"):
        v = clip(x)
        known = v[:context]
        mean, sd = moments(known, ~np.isnan(known))
        return np.nan_to_num(
            clip((v - mean) / (sd + np.float32(1e-6))), nan=0.0, posinf=0.0, neginf=0.0
        )


def attention_cpu(q, k, v, scale):
    result = np.empty_like(q)
    for h in range(q.shape[1]):
        attention = (q[:, h] @ k[:, h].T) * scale
        attention = np.exp(attention - attention.max(1, keepdims=True))
        attention /= attention.sum(1, keepdims=True)
        result[:, h] = attention @ v[:, h]
    return result


def forward(xs, ys, small, linear, attention=attention_cpu):
    context = ys.shape[1]
    result = []
    initial = small["thinking_embed"]
    nthink = len(initial)
    eval_pos = context + nthink
    for sample, y in zip(xs, ys, strict=True):
        x = norm(linear(preprocessing(sample, context), "encoder"))
        x = np.concatenate((initial, x), axis=0)
        for layer in range(32):
            stem = f"transformer_encoder.{layer}."
            y0 = f"reg_y_encoders.{layer}."
            embed = norm(linear(gelu(linear(y[:, None], y0 + "0")), y0 + "2"))
            ye = np.concatenate(
                (np.zeros((nthink, embed.shape[-1]), np.float32), embed)
            )
            h = norm(
                x, small[stem + "attn_norm.weight"], small[stem + "attn_norm.bias"]
            )
            q = linear(h, stem + "q_proj")
            gate = expit(linear(q, stem + "q_gate"))[:, :, None]
            k = linear(h[:eval_pos], stem + "k_proj")
            v = linear(np.concatenate((h[:eval_pos], ye), axis=1), stem + "v_proj")
            q = norm(q.reshape(-1, 8, 64), small[stem + "q_norm.weight"], rms=True)
            k = norm(k.reshape(-1, 8, 64), small[stem + "k_norm.weight"], rms=True)
            n = np.minimum(np.float32(eval_pos), small[stem + "max_len_f"])
            scale = np.float32(0.125) * (
                1
                + small[stem + "kappa"] * np.maximum(0, np.log(n / small[stem + "n0"]))
            )
            mixed = attention(q, k, v.reshape(-1, 8, 64), np.float32(scale)) * gate
            residual = linear(mixed.reshape(-1, 512), stem + "out_proj")
            h = norm(
                x + residual,
                small[stem + "ff_norm.weight"],
                small[stem + "ff_norm.bias"],
            )
            u, v = np.split(linear(h, stem + "ff.up"), 2, axis=-1)
            ff = linear((expit(u) * u) * v, stem + "ff.down")
            x = x + (residual + ff)
        result.append(linear(gelu(linear(x[eval_pos:], "head.0")), "head.2"))
    return np.stack(result, axis=1)


class ResidentProducts:
    def __init__(self, rt, state):
        self.rt = rt
        self.state = state
        self.blas = c.CDLL("libcublas.so.12")
        p = c.c_void_p
        cint = c.c_int
        self.handle = p()
        self.blas.cublasCreate_v2.argtypes = [c.POINTER(p)]
        self.check(self.blas.cublasCreate_v2(c.byref(self.handle)))
        self.blas.cublasSgemm_v2.argtypes = [
            p,
            cint,
            cint,
            cint,
            cint,
            cint,
            c.POINTER(c.c_float),
            p,
            cint,
            p,
            cint,
            c.POINTER(c.c_float),
            p,
            cint,
        ]
        rt.cudaFree.argtypes = [p]
        self.slots = {}
        self.one = c.c_float(1)
        self.zero = c.c_float(0)
        self.small = {}
        for k, (ptr, shape) in state.items():
            if len(shape) < 2 or k == "thinking_embed":
                arr = np.empty(shape, dtype=np.float32)
                self.copy(arr.ctypes.data, ptr, arr.nbytes, 2)
                self.small[k] = arr

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"Native CUDA call returned {code}")

    def copy(self, destination, source, size, kind):
        self.check(
            self.rt.cudaMemcpy(c.c_void_p(destination), c.c_void_p(source), size, kind)
        )

    def slot(self, key, size):
        old, length = self.slots.get(key, (None, 0))
        if length < size:
            if old:
                self.check(self.rt.cudaFree(c.c_void_p(old)))
            handle = c.c_void_p()
            self.check(self.rt.cudaMalloc(c.byref(handle), size))
            self.slots[key] = handle.value, size
        return self.slots[key][0]

    def product(self, x, weight):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if isinstance(weight, tuple):
            ptr, (out, dim) = weight
        else:
            w = np.ascontiguousarray(weight, dtype=np.float32)
            out, dim = w.shape
            ptr = self.slot("other", w.nbytes)
            self.copy(ptr, w.ctypes.data, w.nbytes, 1)
        rows, n = x.shape
        if n != dim:
            raise ValueError("Nonconforming linear maps")
        result = np.empty((rows, out), np.float32)
        a = self.slot("left", x.nbytes)
        r = self.slot("output", result.nbytes)
        self.copy(a, x.ctypes.data, x.nbytes, 1)
        # Row-major X @ W.T is column-major opT(W) @ opN(X) with contiguous leading dimensions.
        self.check(
            self.blas.cublasSgemm_v2(
                self.handle,
                1,
                0,
                out,
                rows,
                dim,
                c.byref(self.one),
                c.c_void_p(ptr),
                dim,
                c.c_void_p(a),
                dim,
                c.byref(self.zero),
                c.c_void_p(r),
                out,
            )
        )
        self.copy(result.ctypes.data, r, result.nbytes, 2)
        return result

    def linear(self, x, path):
        y = self.product(x, self.state[path + ".weight"])
        bias = self.small.get(path + ".bias")
        return y if bias is None else y + bias

    def attention(self, q, k, v, scale):
        out = np.empty_like(q)
        for h in range(q.shape[1]):
            prob = self.product(q[:, h], k[:, h]) * scale
            prob -= prob.max(axis=1, keepdims=True)
            np.exp(prob, out=prob)
            prob /= prob.sum(axis=1, keepdims=True)
            out[:, h] = self.product(prob, v[:, h].T)
        return out


def emit(label, **details):
    peak = next(
        l.split()[1]
        for l in Path("/proc/self/status").read_text().splitlines()
        if l.startswith("VmHWM:")
    )
    print(
        json.dumps({"event": label, "peak_rss_kib": int(peak), **details}),
        file=sys.stderr,
        flush=True,
    )


def hydrate(raw):
    rt = c.CDLL("libcudart.so.12")
    rt.cudaMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
    rt.cudaMemcpy.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int]
    initial = raw.read(8)
    size = struct.unpack("<Q", initial)[0]
    if size > 1048576:
        raise ValueError("Invalid safetensors metadata size")
    header = raw.read(size)
    digest = hashlib.sha256(initial + header)
    specs = json.loads(header)
    specs.pop("__metadata__")
    buffer = bytearray(256 * 1024)
    view = memoryview(buffer)
    staging = (c.c_char * len(buffer)).from_buffer(buffer)
    position = 0
    state = {}
    for key, spec in sorted(specs.items(), key=lambda v: v[1]["data_offsets"][0]):
        lo, hi = spec["data_offsets"]
        shape = tuple(spec["shape"])
        if (
            spec["dtype"] != "F32"
            or lo != position
            or hi - lo != 4 * np.prod(shape, dtype=np.int64)
        ):
            raise ValueError(f"Unexpected checkpoint layout at {key}")
        ptr = c.c_void_p()
        ResidentProducts.check(rt.cudaMalloc(c.byref(ptr), hi - lo))
        while position < hi:
            n = min(len(view), hi - position)
            if raw.readinto(view[:n]) != n:
                raise EOFError("Short model checkpoint")
            ResidentProducts.check(
                rt.cudaMemcpy(
                    c.c_void_p(ptr.value + position - lo), c.addressof(staging), n, 1
                )
            )
            digest.update(view[:n])
            position += n
        state[key] = (ptr.value, shape)
    if digest.hexdigest() != PINNED or raw.read(1) or len(state) != 679:
        raise ValueError("Incomplete or different TabDPT checkpoint")
    return ResidentProducts(rt, state)


def work():
    # Physical GPU 3 was reserved for this benchmark. Refuse an occupied device.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("The bridge requires its designated GPU")
    status = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "3",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if any(float(n) > 8 for n in status.strip().split(",")):
        raise RuntimeError("Designated GPU is occupied")
    available = int(
        next(
            s.split()[1]
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith("MemAvailable:")
        )
    )
    if available < 650000:
        raise RuntimeError("Insufficient bounded host headroom")
    packet = sys.stdin.buffer.read()
    if hashlib.sha256(packet).hexdigest() != sys.argv[1]:
        raise ValueError("Different context packet")
    with urllib.request.urlopen(PUBLICATION, timeout=60) as raw:
        if raw.status != 200:
            raise ValueError("Incomplete pinned source")
        products = hydrate(raw)
    emit("loaded", checkpoint=PINNED)
    archive = io.BytesIO()
    start = time.monotonic()
    with (
        np.load(io.BytesIO(packet), allow_pickle=False) as inputs,
        zipfile.ZipFile(
            archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
        ) as outputs,
    ):
        keys = sorted(k[:-2] for k in inputs.files if k.endswith("_x"))
        for key in keys:
            prediction = forward(
                inputs[key + "_x"],
                inputs[key + "_y"],
                products.small,
                products.linear,
                products.attention,
            )
            if not np.isfinite(prediction).all():
                raise ValueError("Nonfinite forecast")
            with outputs.open(key + ".npy", "w") as numerical:
                np.lib.format.write_array(numerical, prediction, allow_pickle=False)
            emit("forecast", case=key, seconds=time.monotonic() - start)
    body = archive.getvalue()
    emit("complete", output_bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    sys.stdout.buffer.write(body)


if __name__ == "__main__":
    work()
