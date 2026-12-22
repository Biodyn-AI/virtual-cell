"""Read permitted brightfield images and return pixel identities, features and original-value planes."""

import hashlib
import io
import json
import sys
import tarfile
import time
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image
from repeat_label_free_count_features import measure
from repeat_label_free_count_jump_optical import optical_summaries


def add(archive, name, payload):
    item = tarfile.TarInfo(name)
    item.size = len(payload)
    archive.addfile(item, io.BytesIO(payload))


def process(rows, output):
    with tarfile.open(fileobj=output, mode="w|") as archive:
        for row in rows:
            key = row["brightfield"]
            if not key.startswith(
                f"cpg0016-jump/source_{row['site']}/images/"
            ) or not key.endswith(".tif"):
                raise ValueError("Unregistered brightfield archive path")
            url = "https://cellpainting-gallery.s3.amazonaws.com/" + quote(
                key, safe="/"
            )
            for attempt in range(5):
                try:
                    with urlopen(url, timeout=60) as response:
                        source = response.read()
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
            with Image.open(io.BytesIO(source)) as img:
                if getattr(img, "n_frames", 1) != 1:
                    raise ValueError("Expected one native brightfield plane")
                plane = np.asarray(img)
            if plane.ndim != 2 or plane.dtype != np.uint16:
                raise ValueError(
                    f"Unverified brightfield shape/type {plane.shape}, {plane.dtype}"
                )
            measurements = {
                "id": row["id"],
                "group": row["group"],
                "role": row["role"],
                "pixels_sha256": hashlib.sha256(plane.tobytes()).hexdigest(),
                "native_sha256": hashlib.sha256(source).hexdigest(),
                "shape": list(plane.shape),
                "dtype": str(plane.dtype),
                "features": measure(plane),
                "optical": optical_summaries(plane),
            }
            buf = io.BytesIO()
            np.savez_compressed(buf, brightfield=plane)
            add(archive, row["id"] + "/masked_brightfield.npz", buf.getvalue())
            add(
                archive,
                row["id"] + "/remote_observed.json",
                json.dumps(measurements, allow_nan=False).encode(),
            )


if __name__ == "__main__":
    process(json.load(sys.stdin), sys.stdout.buffer)
