import io
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def issue(folder,adapter):
    root=Path(__file__).parent;src=folder.parent/'sources_followup/barr_model/Barr2017_DynamicsOfP21_SBtoolbox.txt'
    expected=json.loads((src.parent/'sources.json').read_text())['files'][src.name]['sha256']
    if digest(src)!=expected:raise ValueError('Incorrect original model')
    eq=root/'repeat_p21_barr_transfer.py';worker=root/'repeat_p21_cross_sectional_model.py'
    code=eq.read_text()+'\n'+worker.read_text().replace('from repeat_p21_barr_transfer import read_equations,simulate','')+'\nimport sys,io\n'
    native=folder/'native.npz'
    if not native.exists():
        output=remote(adapter,code+"b=templates(sys.stdin.buffer.read());s=io.BytesIO();np.savez_compressed(s,**b);sys.stdout.buffer.write(s.getvalue())",src.read_bytes())
        with np.load(io.BytesIO(output)) as b:
            if set(b.files)!={'intact','p53_disabled','clearance_disabled'} or any(b[k].shape!=(462,7) or not np.isfinite(b[k]).all() for k in b.files):raise ValueError('Invalid native template execution')
        native.write_bytes(output)
    for site in ('chapel_hill','zurich'):
        packet=folder/(site+'_packet.npz');check=json.loads(packet.with_suffix('.json').read_text());out=folder/(site+'_model.npz')
        if digest(packet)!=check['packet']:raise ValueError(site)
        if not out.exists():
            with np.load(packet) as b,np.load(native) as c:
                ids=b['ids'];inp=io.BytesIO();np.savez_compressed(inp,x=b['x'],y=b['y'],q=b['q'],ids=ids,**dict(c))
            command="""with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:
 bank=model(b['x'],b['y'],b['q'],{k:b[k] for k in ('intact','p53_disabled','clearance_disabled')});s=io.BytesIO();np.savez_compressed(s,ids=b['ids'],names=np.array(list(bank)),values=np.column_stack(list(bank.values())));sys.stdout.buffer.write(s.getvalue())"""
            output=remote(adapter,code+command,inp.getvalue())
            with np.load(io.BytesIO(output)) as b:
                np.testing.assert_array_equal(ids,b['ids'])
                if b['values'].shape!=(len(ids),73) or len(set(b['names']))!=73 or not np.isfinite(b['values']).all():raise ValueError('Incomplete non-public field')
            out.write_bytes(output)
        save_json(out.with_suffix('.json'),dict(packet=digest(packet),sha256=digest(out),worker=digest(worker),native=digest(native),original=expected,linux='ihor1',methods=73));print(site,'issued 73 models',flush=True)


if __name__=='__main__':issue(Path(sys.argv[1]),Path(sys.argv[2]))
