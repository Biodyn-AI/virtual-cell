"""Verify all 16 historical Lang outputs against native RoadRunner, then issue external forecasts."""
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

def run(folder,adapter):
    source=folder.parent/'sources_followup/barr_model/optical_sources/lang_external'
    manifest=json.loads((source/'source_receipt.json').read_text())
    reference=json.loads(gzip.decompress((Path(__file__).resolve().parents[1]/'results/competitive_cycle_lang_scores.json.gz').read_bytes()))['reference']
    inputs=io.BytesIO()
    with zipfile.ZipFile(inputs,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,rec in manifest.items():
            path=source/name
            if digest(path)!=rec['sha256'] or digest(path)!=reference['sha256'][name]:raise ValueError(name)
            z.writestr(name,path.read_bytes())
    worker=Path(__file__).with_name('repeat_p21_lang_replay.py');code="""
import sys,zipfile,json
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
    curves,verification=run_network(z.read('competitive_cycle_lang.sbml'),*[table_bytes(z.read('competitive_cycle_lang_'+k+'.tsv')) for k in ('observables','parameters','measurements')])
s=io.BytesIO();np.savez_compressed(s,**curves,verification=np.array(json.dumps(verification)));sys.stdout.buffer.write(s.getvalue())
"""
    output=remote(adapter,worker.read_text()+code,inputs.getvalue())
    with np.load(io.BytesIO(output)) as raw:
        ver=json.loads(raw['verification'].item());curves={k:raw[k] for k in raw.files if k!='verification'}
    if set(ver['source_fit'])!=set(reference['source_fit']) or len(ver['source_fit'])!=16:raise ValueError('Different measurement roster')
    diffs={}
    for name,row in ver['source_fit'].items():
        old=reference['source_fit'][name]
        if row['n']!=old['n'] or old['n']!=600:raise ValueError(name)
        errors={k:abs(row[k]-old[k]) for k in ('rmse','pearson_r','relative_rmse_vs_mean')}
        if max(errors.values())>=.0001:raise ValueError((name,errors))
        diffs[name]=errors
    for k,row in ver['cycles'].items():
        if abs(row['period_h']-reference['cycles'][k]['period_h'])>1/60+1e-9:raise ValueError(('period',k,row))
    p=folder/'native.npz';save_npz(p,curves)
    save_json(folder/'native_verified.json',dict(original=manifest,worker=digest(worker),native=digest(p),linux='ihor1',
        independently_executed_reference=reference,actual=ver,absolute_differences=diffs,registration=digest(folder/'registration.md')))
    print(ver['cycles'],max(max(x.values()) for x in diffs.values()),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
