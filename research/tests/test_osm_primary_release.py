import gzip
import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_osm_primary_release import check_source


def test_lossless_source_requires_both_archived_and_original_hash(tmp_path):
    f=tmp_path/"m.gz"
    raw=b"source probe intensity\n"
    f.write_bytes(gzip.compress(raw))
    record={"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"bytes":f.stat().st_size,
            "source_sha256":hashlib.sha256(raw).hexdigest(),"url":"https://example.org/source"}
    check_source(f,record)
    with pytest.raises(ValueError):
        check_source(f,{**record,"source_sha256":"0"*64})
