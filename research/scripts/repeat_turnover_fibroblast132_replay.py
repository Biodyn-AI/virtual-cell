"""Independently replay the native Copenhagen protein measurements and both point-score fields."""
import csv
import inspect
import io
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_24h_transfer129_release import verify
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def reconstruct(table,genes,channels,lookup):
    grouped={gene:{} for gene in genes}
    header=next(table);gene_column=header.index('PG.Genes')
    locations={physical:[(header.index(pair['1']),header.index(pair['2'])) for pair in injections.values()] for physical,injections in channels.items()}
    for row in table:
        reported={x.strip() for x in row[gene_column].split(';') if x.strip()}
        if len(reported)!=1:continue
        symbol=reported.pop();resolved=set(lookup.get(symbol,[symbol]))
        if len(resolved)!=1:continue
        gene=resolved.pop()
        if gene not in grouped:continue
        for occasion,positions in locations.items():
            samples=grouped[gene].setdefault(occasion,[[] for _ in positions])
            for idx,(left,right) in enumerate(positions):
                try:
                    old,new=float(row[left]),float(row[right])
                except ValueError:continue
                if old>0 and new>0 and np.isfinite(old+new):samples[idx].append(old/(new+old))
    physical=sorted(channels)
    measured=np.full((len(genes),len(physical)),np.nan)
    for i,gene in enumerate(genes):
        for j,occasion in enumerate(physical):
            runs=[median(series) for series in grouped[gene].get(occasion,[]) if series]
            if runs:measured[i,j]=median(runs)
    return measured,physical


def verify_points(cultures,pred):
    selected=[];targets=[]
    for i,row in enumerate(cultures):
        measurements=[float(v) for v in row if np.isfinite(v)]
        if measurements:selected.append(i);targets.append(median(measurements))
    if not selected:return []
    return [float(np.mean([abs(v-float(p)) for v,p in zip(targets,forecast[selected],strict=True)])) for forecast in pred.T]


def run(root,backup):
    out=root/'independent_replay';out.mkdir(exist_ok=True)
    while not (root/'issue_restore.json').exists():time.sleep(5)
    issue=verify(root,backup,'issue')
    original=root/'opaque/copenhagen.tsv';source=json.loads(original.with_name(original.name+'.json').read_text())
    checked(original,source['sha256']);c=json.loads((root/'cohorts.json').read_text())['copenhagen']
    dictionary=json.loads((root.parent/'2026-12-08-repeat-protein-16h-transfer/gene_identifiers.json').read_text())['symbols']
    with np.load(root/'forecasts.npz') as f:ids,names,forecasts=f['ids'],f['names'],f['values']
    adapter=root.parent/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    preamble='import csv,sys,io,json\nfrom statistics import median\nimport numpy as np\n'
    program=preamble+inspect.getsource(reconstruct)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 reader=csv.reader(io.StringIO(b['source'].tobytes().decode('utf-8-sig')),delimiter='\\t')
 m,occasions=reconstruct(reader,b['ids'].tolist(),json.loads(b['channels'].item()),json.loads(b['lookup'].item()))
 buf=io.BytesIO();np.savez_compressed(buf,measured=m,ids=b['ids'],physical=np.array(occasions));sys.stdout.buffer.write(buf.getvalue())
"""
    target=out/'copenhagen_native_reread.npz'
    if not target.exists():
        target.write_bytes(remote(adapter,program,'independent_read',stream_packet(source=np.frombuffer(original.read_bytes(),dtype=np.uint8),ids=ids,channels=json.dumps(c),lookup=json.dumps(dictionary))))
    while not (root/'outcomes/copenhagen.json').exists():time.sleep(5)
    native=root/'outcomes/copenhagen.npz'
    with np.load(native) as a,np.load(target) as b:
        np.testing.assert_equal(a['ids'],b['ids']);np.testing.assert_equal(a['physical'],b['physical']);np.testing.assert_array_equal(a['measured'],b['measured']);n=int(np.isfinite(a['measured']).sum())
    save_json(out/'copenhagen_verified.json',dict(forecast=issue['release'],source=source['sha256'],registered=digest(native),replay=digest(target),finite_gene_harvests=n,implementation=digest(Path(__file__))))
    while not (root/'results.json').exists():time.sleep(5)
    results=json.loads((root/'results.json').read_text());obs={}
    for site in ('copenhagen','philadelphia'):
        with np.load(root/'outcomes'/(site+'.npz')) as s:obs[site]=s['measured']
    shared=np.isfinite(obs['copenhagen']).any(1)&np.isfinite(obs['philadelphia']).any(1);checks={}
    for site,m in obs.items():
        for label,valid in [('all',np.ones(len(ids),bool)),('jointly_observed',shared)]:
            baseline=results['scopes'][site+'_'+label]['scores'];prog=preamble+inspect.getsource(verify_points)+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:print(json.dumps(verify_points(b['obs'],b['pred'])))
"""
            replay=np.array(json.loads(remote(adapter,prog,'independent_scores',stream_packet(obs=m[valid],pred=forecasts[valid]))))
            ref=np.array([baseline['score'][name]['mae'] for name in names])
            np.testing.assert_allclose(ref,replay,rtol=0,atol=2e-14)
            checks[site+'_'+label]=dict(methods=len(ref),maximum=float(max(abs(ref-replay))))
    save_json(out/'score_replay.json',dict(registered=digest(root/'results.json'),forecast=issue['release'],scopes=checks,implementation=digest(Path(__file__))))


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
