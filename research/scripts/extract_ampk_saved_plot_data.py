"""Extract five observables from accepted saved output, never a model run."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path('/home/ubuntu/virtual-human-cell')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
preservation=ROOT/'results/ampk_reference_preservation_v1.json'
assert sha(preservation)=='c13c99868e1417af5247334ce71fd84470283a027bbd091c5e5d5300798af6ec'
manifest=json.loads(preservation.read_text())
raw=next(r for r in manifest['remote_raw_artifacts'] if r['path'].endswith('/tight.npz'))
path=ROOT/raw['path'];assert sha(path)==raw['sha256']
with np.load(path,allow_pickle=False) as saved:
    times=saved['times'].copy();states=saved['stress'].copy()
assert times.shape==(68,) and states.shape==(19,68) and np.isfinite(states).all()
profile=json.loads((ROOT/'models/ampk_reference_v1.json').read_text())['profile']
initial=profile['initials']
ampk_total=sum(initial[s] for s in profile['pools']['AMPK'])
reporter_total=sum(initial[s] for s in profile['pools']['reporter'])
assert min(states[1:4,0])>0 and ampk_total>0 and reporter_total>0
values=np.column_stack((times,states[2]/states[2,0],states[1]/states[1,0],
    states[3]/states[3,0],states[[10,14,15,16]].sum(axis=0)/ampk_total,
    states[18]/reporter_total))
output=ROOT/'results/ampk_saved_trace_plot_v1.csv'
with output.open('x',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['time','ATP_relative','ADP_relative','PCr_relative','AMPK_phospho_fraction','reporter_phospho_fraction']);writer.writerows(values)
assert output.stat().st_size<16384
receipt={'source_npz':raw,'CSV_SHA256':sha(output),'CSV_bytes':output.stat().st_size,
    'rows':68,'denominators':{'ATP_at_stress0':float(states[2,0]),'ADP_at_stress0':float(states[1,0]),'PCr_at_stress0':float(states[3,0]),'AMPK_total':ampk_total,'reporter_total':reporter_total},
    'meaning':'Tight saved source coordinates only. Energy stocks divided by their stress-start values; source phosphorylated fractions. No experimental normalization or physical-unit assignment.',
    'new_model_or_solver_calls':0,'producer_SHA256':sha(__file__)}
with (ROOT/'results/ampk_saved_trace_plot_data_v1.json').open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
print(json.dumps({'CSV_bytes':output.stat().st_size,'CSV_SHA256':sha(output)}))
