"""Stream a release-verified Figshare gzip file in ordered chunks without storing the large CSV."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen


def stream(record, writer):
    size, step = record["size"], 4 << 20

    def fetch(start):
        end = min(size, start + step) - 1
        for attempt in range(6):
            url = record["download_url"] + f"?feng-range-v1={start}-{end}&attempt={attempt}"
            request = Request(url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with urlopen(request, timeout=35) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Server returned a different range")
                    chunk = response.read(end - start + 2)
                if len(chunk) != end - start + 1:
                    raise ValueError("Incomplete range")
                return chunk
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(8, 2 ** attempt))

    checksum = md5()
    starts = iter(range(0, size, step))
    with ThreadPoolExecutor(max_workers=6) as pool:
        queued = deque()
        for first in range(min(8, (size + step - 1) // step)):
            queued.append(pool.submit(fetch, next(starts)))
        while queued:
            block = queued.popleft().result()
            start = next(starts, None)
            if start is not None:
                queued.append(pool.submit(fetch, start))
            checksum.update(block)
            writer.write(block)
    if checksum.hexdigest() != record["computed_md5"]:
        raise ValueError("Figshare release MD5 mismatch")
    print("Verified " + record["name"] + " " + checksum.hexdigest(), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    records = json.loads(args.manifest.read_bytes())["files"]
    stream(next(r for r in records if r["name"] == args.name), sys.stdout.buffer)
