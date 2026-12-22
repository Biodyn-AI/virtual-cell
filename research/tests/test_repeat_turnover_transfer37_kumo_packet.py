import numpy as np
import pytest

from repeat_turnover_transfer37_kumo_packet import certify


def test_packet_must_match_the_frozen_training_and_query_rows():
    full = np.arange(12.0).reshape(4, 3)
    local = dict(
        full=full, ids=np.array(["A", "B", "C", "D"]),
        train=np.array([True, False, True, False]),
        test=np.array([False, True, False, True]), y=np.array([0.3, np.nan, 0.4, np.nan]),
    )
    x, y, q = full[[0, 2]], local["y"][[0, 2]], full[[1, 3]]
    packet = certify(local, x, y, q)
    assert packet["query_ids"].tolist() == ["B", "D"]
    with pytest.raises(ValueError, match="original"):
        certify(local, x, y, q[::-1])
    local["y"][1] = 0.5
    with pytest.raises(ValueError, match="masked"):
        certify(local, x, y, q)


@pytest.mark.parametrize("size", ["small", "large"])
def test_capture_invokes_its_own_official_engine_before_reading_any_query(tmp_path, size):
    import hashlib,json
    from repeat_turnover_transfer37_kumo_packet import capture
    root=tmp_path/'study';stage=tmp_path/size
    for folder in ('models','peptide/models','repro'):(root/folder).mkdir(parents=True)
    full=np.arange(12.).reshape(4,3);train=np.array([True,False,True,False]);query=~train
    dest=root/'models/nagoya_features.npz'
    np.savez(dest,ids=np.array(list('abcd')),y=np.array([.2,np.nan,.3,np.nan]),full=full,train=train,test=query)
    (root/'peptide/models/nagoya_peptides.json').write_text(json.dumps({'lower_features':hashlib.sha256(dest.read_bytes()).hexdigest()}))
    (root/'repro/repeat_turnover_multichemistry_fit.py').write_text(
        "import numpy as np\npublic=None\ndef issue(root,site,task,weights):\n"
        f"    assert task=='kumo_{size}'\n"
        "    with np.load(root/'models/nagoya_features.npz') as z:\n"
        "        public(z['full'][z['train']],z['y'][z['train']],z['full'][z['test']],task,weights)\n")
    capture(root,stage,size=size)
    assert json.loads((stage/'packet.json').read_text())['size']==size
    with np.load(stage/'packet.npz') as b: assert list(b['query_ids'])==['b','d']
