import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_clock_replay_recalculates_times_and_labels_saved_http_errors(tmp_path):
    from replay_lfct import clock_rows
    record = {"field": "FLD_1", "url": "https://example.org/source", "n_frames": 289,
              "images": {str(i): {"clock": f"2021-01-{d:02d}T09:00:00", "tags": {
                  "Plate": "1", "Well": "A1", "ObjectiveSize": "20", "ImageWidthMicrons": "200",
                  "ImageHeightMicrons": "120", "HorizontalOffsetMicrons": "3", "VerticalOffsetMicrons": "4"}}
                         for i, d in ((1, 1), (145, 2), (289, 3))}}
    raw = tmp_path / "FLD_1-tiff-metadata.json.gz"
    raw.write_bytes(gzip.compress(json.dumps(record).encode(), mtime=0))
    digest = sha256(raw.read_bytes()).hexdigest()
    saved = {"FLD_1": {"receipt_sha256": digest, "clocks": []},
             "FLD_2": {"error": "HTTP Error 404", "source": "https://example.org/absent"}}
    table, errors = clock_rows(tmp_path, saved)
    assert [r["hours"] for r in table["FLD_1"]["clocks"]] == [0, 24, 48]
    assert errors == ["FLD_2"]
    with pytest.raises(ValueError, match="receipt"):
        clock_rows(tmp_path, {"FLD_1": {"receipt_sha256": "wrong"}})
