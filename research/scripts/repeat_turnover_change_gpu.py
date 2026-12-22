"""Qualify native Linux GPU regressions against all raw seed vectors and original protein-scale predictions."""
from pathlib import Path
import json
import sys
import fcntl
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def discrepancy(reference,candidate,max_tol,mean_tol):
    if reference.shape!=candidate.shape:raise ValueError('Different receiving arrays')
    delta=np.abs(reference.astype(np.float64)-candidate)
    maximum=np.atleast_1d(delta.max(axis=0)).tolist();mean=np.atleast_1d(delta.mean(axis=0)).tolist()
    if not np.isfinite(delta).all() or max(maximum)>max_tol or max(mean)>mean_tol:
        raise ValueError(f'Original numerical tolerance failed: maximum {max(maximum)}, mean {max(mean)}')
    return dict(maximum=maximum,mean=mean,values=int(delta.size))


def locations(stage,label):
    return stage/'gpu_tabdpt'/label,stage/'reference_tabdpt'/label,stage/(label+'_packet.npz')


def launch_local(stage,label,mode):
    from repeat_erk_tabdpt_resident import issue_mode
    case,ref,packet=locations(stage,label);case.mkdir(parents=True,exist_ok=True)
    spec=json.loads((stage/'source_packets.json').read_text())
    if spec['cases'][label]!=digest(packet) or json.loads(packet.with_suffix('.json').read_text())['held_protein_outcomes']:
        raise ValueError('Different original receiving design')
    matched=case/'matched_source.npz'
    if not matched.exists():
        with np.load(packet) as b:
            # This packet already contains the signed direct or residual calibration labels.
            # The original study issuer restores any kinetic baseline after public() returns.
            save_npz(matched,dict(x=b['x'],y=b['y'],q=b['q'],base=np.zeros(len(b['y'])),offset=np.zeros(len(b['q'])),
                                   ids=b['ids'],train_ids=b['train_ids']))
    with np.load(packet) as b,np.load(matched) as c:
        for k in ('x','y','q','train_ids','ids'):np.testing.assert_equal(b[k],c[k])
        if c['base'].any() or c['offset'].any():raise ValueError('Duplicate kinetic offset')
    save_json(case/'masked_design_receipt.json',dict(matched_group=label,source_packet_sha256=digest(matched),
              original_packet=digest(packet),held_protein_outcomes=0))
    with open('/tmp/vcell-balanced-erk-reference.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);issue_mode(case,stage.parent.parents[1],'direct',mode=='prepare')


def compare_raw(stage,label):
    case,ref,packet=locations(stage,label);folder=case/'direct'
    meta=json.loads((ref/'verified.json').read_text());source=json.loads((folder/'capture.json').read_text())
    if (meta['packet']!=digest(packet) or meta['files']['contexts.npz']!=digest(ref/'contexts.npz')
            or meta['files']['cpu_logits.npz']!=digest(ref/'cpu_logits.npz')
            or source['issues'][0]!=digest(folder/'chunk_00.npz')):raise ValueError('Unverified receiving-block control')
    with np.load(ref/'contexts.npz') as cpu,np.load(folder/'chunk_00.npz') as whole:
        if set(cpu)!=set(whole) or len(cpu)!=16:raise ValueError('Missing original ensemble')
        for k in cpu:np.testing.assert_equal(cpu[k],whole[k])
    gpu=case/'gpu_logits.npz';gpu_meta=json.loads(gpu.with_suffix('.json').read_text())
    if gpu_meta['input_sha256']!=digest(ref/'contexts.npz') or gpu_meta['output_sha256']!=digest(gpu):raise ValueError('Different raw GPU execution')
    with np.load(ref/'cpu_logits.npz') as cpu,np.load(gpu) as g:
        if sorted(cpu)!=sorted(g) or len(g)!=8:raise ValueError('Missing cohort seed')
        checks={}
        for k in g:
            if g[k].shape!=(meta['reference_queries'],1,2064):raise ValueError('Native head dimensions differ')
            checks[k]=discrepancy(cpu[k].ravel(),g[k].ravel(),.001,.00005)
    save_json(case/'raw_verified.json',dict(packet=digest(packet),seeds=checks,reference=digest(ref/'verified.json'),
              gpu=digest(gpu),capture=digest(folder/'capture.json')))


def conclude(stage,label):
    case,ref,packet=locations(stage,label);folder=case/'direct'
    raw=json.loads((case/'raw_verified.json').read_text());reference=json.loads((ref/'verified.json').read_text())
    capture=json.loads((folder/'capture.json').read_text());issued=json.loads((folder/'scored_contexts.json').read_text())
    group=next(p for p in sorted(folder.glob('group_00_*.npz')) if not p.stem.endswith('_input'))
    if (raw['packet']!=digest(packet) or raw['gpu']!=digest(case/'gpu_logits.npz') or
        issued['staged_bank_sha256']!=digest(folder/'staged_bank.npz') or sorted(issued['reduced_blocks'])!=list(range(capture['chunks']))):
        raise ValueError('Incomplete original numerical checks')
    with np.load(group) as batch,np.load(case/'gpu_logits.npz') as gpu:
        native=np.zeros_like(gpu['case_00'][:,0,16:])
        for j in range(8):native+=gpu[f'case_{j:02d}'][:,0,16:]
        native/=np.float32(8)
        average=discrepancy(native.ravel(),batch['block_00'].ravel(),.001,.00005)
    target=ref/'cpu_summaries.npz'
    if digest(target)!=reference['files']['cpu_summaries.npz']:raise ValueError('Different native protein units')
    with np.load(target) as cpu,np.load(folder/'staged_bank.npz') as returned,np.load(packet) as b:
        n=len(cpu['ids']);np.testing.assert_equal(b['ids'],returned['ids']);np.testing.assert_equal(b['train_ids'],returned['train_ids'])
        np.testing.assert_equal(returned['ids'][:n],cpu['ids']);np.testing.assert_equal(cpu['names'],returned['names'])
        summary=discrepancy(cpu['values'],returned['values'][:n],1e-5,2e-6)
        save_npz(case/'qualified_bank.npz',dict(ids=b['ids'],train_ids=b['train_ids'],
                 names=np.array(['tabdpt/'+k for k in returned['names']]),values=returned['values']))
    save_json(case/'numerical_acceptance.json',dict(packet=digest(packet),raw=digest(case/'raw_verified.json'),
              queries=issued['query_rows'],official_cpu_query_rows=n,whole_independent_reference=reference['entire_physical_bank'],
              units='signed old-protein fraction or its prespecified kinetic residual',protein_summary=summary,
              regression_mean_logits=average,all_native_chunks=issued['reduced_blocks'],output=digest(case/'qualified_bank.npz')))


if __name__=='__main__':
    mode,stage,label=sys.argv[1:4];stage=Path(stage).resolve()
    if mode in ('prepare','replay'):launch_local(stage,label,mode)
    elif mode=='raw':compare_raw(stage,label)
    elif mode=='conclude':conclude(stage,label)
    else:raise ValueError(mode)
