import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_trplet import chunk_starts


def test_native_shards_cover_every_original_chunk_once_including_last_short_chunk():
    chunks=[list(chunk_starts(67,k,4)) for k in range(4)]
    assert sorted(i for part in chunks for i in part)==list(chunk_starts(67,0,1))
    assert chunks==[[0,40],[10,50],[20,60],[30]]
    with pytest.raises(ValueError):chunk_starts(12,2,2)
