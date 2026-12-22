"""Issue source-trained optical predictions without reading receiving p21."""
import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

SITES = ('harvard','zurich')
NAMES = 43


def issue(folder, adapter):
    prior = folder.parent/'cross_sectional_87'
    native = prior/'native.npz'
    cert = json.loads((prior/'chapel_hill_model.json').read_text())
    if cert['native'] != digest(native):
        raise ValueError('Different source-executed native state trajectories')
    code = Path(__file__).with_name('repeat_p21_external_model.py')
    packets = {}
    for site in SITES:
        p = folder/(site+'_packet.npz')
        meta = json.loads(p.with_suffix('.json').read_text())
        if digest(p) != meta['packet'] or meta['query_p21_read'] != 0:
            raise ValueError(site)
        with np.load(p) as b:
            packets[site] = dict(b)
    one, two = (packets[s] for s in SITES)
    for k in ('x','y','train_ids','features'):
        np.testing.assert_array_equal(one[k],two[k])
    source = io.BytesIO()
    with np.load(native) as curves:
        np.savez_compressed(source,x=one['x'],y=one['y'],q=np.vstack([one['q'],two['q']]),**dict(curves))
    recipe = """
import io,json,sys
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
    predictions,metadata=estimate(b['x'],b['y'],b['q'],{k:b[k] for k in NATIVE})
s=io.BytesIO()
np.savez_compressed(s,names=np.array(list(predictions)),values=np.column_stack(list(predictions.values())),metadata=np.array(json.dumps(metadata)))
sys.stdout.buffer.write(s.getvalue())
"""
    original = remote(adapter, code.read_text()+recipe, source.getvalue())
    with np.load(io.BytesIO(original)) as b:
        names = b['names']; values = b['values']; weights = json.loads(b['metadata'].item())
    if len(set(names)) != NAMES or values.shape != (len(one['q'])+len(two['q']),NAMES) or not np.isfinite(values).all():
        raise ValueError(('Incomplete external field',values.shape,len(set(names))))
    start = 0
    for site,packet in packets.items():
        end = start+len(packet['ids'])
        path = folder/(site+'_model.npz')
        save_npz(path,dict(ids=packet['ids'],train_ids=packet['train_ids'],names=names,values=values[start:end]))
        save_json(path.with_suffix('.json'),dict(packet=digest(folder/(site+'_packet.npz')),sha256=digest(path),
            engine='ihor1 Linux CPU; 250 MiB isolated unit',worker=digest(code),native=digest(native),
            query_p21_read=0,source_weights=weights,methods=len(names)))
        start=end
        print(site,len(packet['ids']),len(names),flush=True)


if __name__ == '__main__':
    issue(Path(sys.argv[1]),Path(sys.argv[2]))
