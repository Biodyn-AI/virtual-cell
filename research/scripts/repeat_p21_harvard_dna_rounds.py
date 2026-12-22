"""Reopen the two physical Harvard DNA stains and compare them within the frozen 53 fields."""
import inspect
import io
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata, spearmanr
from repeat_p21_barr_issue import remote
from repeat_p21_external_score import harvard_draws
from repeat_p21_external_source import HARVARD, source_cells
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def conditional_rho(y, x, area):
    values = rankdata(np.column_stack([y,x,area]), axis=0)
    values -= values.mean(axis=0)
    outcome, signal, size = values.T
    if size @ size:
        outcome = outcome - size * ((outcome @ size)/(size @ size))
        signal = signal - size * ((signal @ size)/(size @ size))
    scale = np.linalg.norm(outcome)*np.linalg.norm(signal)
    return float((outcome @ signal) / scale) if scale > 1e-12 else 0.


def estimate(payload):
    with np.load(payload) as b:
        fields, raw, target, original = [b[k] for k in ('fields','raw','target','original')]
        native_fields = b['native_fields']
        frozen = b['frozen_inverse_dna']
        doses = dict(zip(b['well_names'],b['doses']))
    unique = sorted(set(fields))
    np.testing.assert_equal(unique,native_fields)
    rows=[]
    for field in unique:
        select=fields==field
        first,second,area,prb=raw[select].T
        p21=target[select]
        keys=['nominated','inverse_dna_1','inverse_dna_2','inverse_dna_mean_1','inverse_dna_mean_2','inverse_area','inverse_prb',
              'inverse_dna_1_controlling_area','inverse_dna_2_controlling_area','dna_rounds','dna_mean_rounds']
        measurements=[(p21,original[select]),(p21,-first),(p21,-second),(p21,-first/area),(p21,-second/area),
                      (p21,-area),(p21,-prb)]
        rho=lambda a,b: float(spearmanr(a,b).statistic) if np.ptp(a) and np.ptp(b) else 0.
        metrics=[rho(a,b) for a,b in measurements]+[conditional_rho(p21,-first,area),conditional_rho(p21,-second,area),
                                                      rho(first,second),rho(first/area,second/area)]
        rows.append(metrics)
    values=np.asarray(rows)
    np.testing.assert_allclose(values[:,1],frozen,atol=1e-12)
    wells=np.asarray([f.split('/')[0] for f in unique])
    rng=np.random.default_rng(88026)
    summaries={}
    for name in ['all','vehicle','treated']+sorted(set(wells)):
        mask=np.ones(len(wells),bool) if name=='all' else np.array([doses[w]==0 for w in wells]) if name=='vehicle' else np.array([doses[w]!=0 for w in wells]) if name=='treated' else wells==name
        local=values[mask];groups=wells[mask]
        point=np.mean([local[groups==w].mean(axis=0) for w in sorted(set(groups))],axis=0)
        draws=harvard_draws(local,groups,4096,rng)
        comparisons={}
        for i,k in enumerate(keys):
            comparisons[k]=dict(spearman=float(point[i]),interval_95=np.quantile(draws[:,i],[.025,.975]).tolist())
        for label,i,j in [('repeat_minus_first',2,1),('mean2_minus_mean1',4,3),('size_adjusted_repeat_minus_first',8,7),
                          ('first_minus_size_adjusted',1,7),('repeat_minus_size_adjusted',2,8),('first_minus_mean1',1,3)]:
            comparisons[label]=dict(difference=float(point[i]-point[j]),interval_95=np.quantile(draws[:,i]-draws[:,j],[.025,.975]).tolist())
        summaries[name]=dict(fields=int(mask.sum()),wells=sorted(set(groups)),doses_uM=[float(doses[w]) for w in sorted(set(groups))],measurements=comparisons)
    return dict(field_names=unique,metric_order=keys,field_estimates=values.tolist(),summary=summaries)


def run(folder,adapter):
    source=folder/'harvard_roster.json';declared=json.loads(source.read_text())
    book=folder.parent/'sources_followup/barr_model/optical_sources'/HARVARD
    if digest(book)!=declared['source_sha256']:
        raise ValueError('Different original Harvard workbook')
    held=json.loads((folder/'held_results.json').read_text())['groups']['harvard']
    with np.load(folder/'harvard_outcomes.npz') as e,np.load(folder/'harvard_frozen.npz') as f:
        ids=e['ids'];np.testing.assert_equal(ids,f['ids']);target=e['target'];field_keys=f['fields'];names=f['names'].tolist()
        original=f['values'][:,names.index('convex_intact')]
    raw_keys=[key.removeprefix('harvard/') for key in ids]
    cells, received=source_cells(folder,'harvard',set(raw_keys))
    np.testing.assert_equal(target,[received[k] for k in raw_keys])
    raw=np.array([[cells[k][j] for j in ('dna','dna2','area','prb')] for k in raw_keys])
    labels=sorted(set(field_keys))
    wells=sorted(held['wells'])
    doses=[float(declared['independent_dna_rounds'][w]['dose_uM']) for w in wells]
    inverse=[held['fields'][field]['metrics'][0][held['method_order'].index('inverse_dna')] for field in labels]
    packet=io.BytesIO()
    np.savez_compressed(packet,raw=raw,target=target,original=original,fields=field_keys,native_fields=labels,
                        frozen_inverse_dna=inverse,well_names=wells,doses=doses)
    code='import numpy as np,io,sys,json\nfrom scipy.stats import spearmanr,rankdata\n'
    code+='\n'.join(inspect.getsource(p) for p in (conditional_rho,harvard_draws,estimate))
    code+='\nprint(json.dumps(estimate(io.BytesIO(sys.stdin.buffer.read())),allow_nan=False))'
    stats=json.loads(remote(adapter,code,packet.getvalue()))
    stats.update(analysis='Post-disclosure measurement diagnostic',physical_nuclei=len(ids),workbook=digest(book),
                 frozen_field=digest(folder/'harvard_frozen.npz'),original_estimates=digest(folder/'held_results.json'),script=digest(Path(__file__)))
    save_json(folder/'harvard_dna_diagnostic.json',stats)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
