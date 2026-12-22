"""Read retained HDF5/owned JSON copies only; never import a source solver."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if os.environ.get('LD_LIBRARY_PATH'):raise RuntimeError('Separate h5py-only reader required')
    import h5py
    import numpy as np
    if any(name in sys.modules for name in ['lm','_pythonlm','pyLM']):raise RuntimeError('No engine in plotting reader')
    assert h5py.__version__=='3.16.0' and np.__version__=='2.4.6'
    summary=ROOT/'results/isosplicer_native_ssa_v1.json';result=json.loads(summary.read_text())
    assert result['passed'] and sha(summary)=='1e6f114dc9ea41c7751b9b7abb7f9d9f8a0f30254731c753de174f6f1f0f0af1'
    plan=json.loads((ROOT/'models/isosplicer_native_ssa_protocol_v1.json').read_text())
    graph=json.loads(Path(plan['accepted_graph']).read_text());names=graph['species']
    private=Path(result['private_prefix']);engine=json.loads((private/'engine.json').read_text())
    source_file=private/'SRSF6.lm';assert sha(source_file)==engine['native_file_SHA256']
    archive=Path(result['raw_archive']['path']);assert sha(archive)==result['raw_archive']['SHA256']
    with h5py.File(source_file,'r') as handle:
        group=handle['Simulations/0000001'];times=group['SpeciesCountTimes'][...];counts=group['SpeciesCounts'][...]
    rna=[name for name in names if name.startswith('m_')];factors=['u1','u2','tri']
    hooks=engine['observation']['hooks'];counter_events=[];resets=[]
    trsc=names.index('g_SRSF6_1')
    for entry in hooks:
        changes={name:int(entry['after'][names.index(name)]-entry['before'][names.index(name)])
                 for name in rna if entry['after'][names.index(name)]!=entry['before'][names.index(name)]}
        if changes:counter_events.append({'source_time':entry['time'],'source_counter_deltas':changes})
        if entry['before'][trsc]>0 and entry['after'][trsc]==0:
            resets.append({'source_time':entry['time'],'source_position_after':entry['trsc_states_after']['SRSF6']['1']['position'],
                'free_factor_before_after':{name:[entry['before'][names.index(name)],entry['after'][names.index(name)]] for name in factors},
                'source_overwrite_targets':plan['free_factor_reset_targets'],
                'evidence':'Copied active-transcription marker1→0 and source completion branch; includes overwrites with zero net change.'})
    data={'schema':'vhcell.isosplicer_source_diagnostic_plot_data.v1',
        'authoritative_archive_SHA256':result['raw_archive']['SHA256'],'summary_SHA256':sha(summary),
        'protocol_SHA256':result['protocol_SHA256'],'native_file_SHA256':sha(source_file),
        'time_unit':'source-model time, no independent physiological calibration',
        'counter_meaning':'Source isoform/splicing-completion counters only; no matureRNA,3prime-processing,cap/polyA or export claim.',
        'stored_time_convention':'Native integer grid is recorded before the crossing event (native1e-9 comparison); final fill uses the last state.',
        'callback_time_convention':'Actual post-event source-hook times. Position is the copied post-hook source variable, including resets; no interpolation/grid reassignment.',
        'initial_free_factor_counts':{name:graph['initial_counts'][name] for name in factors},
        'stored':{'time':times.tolist(),'source_splicing_counters':{name:counts[:,names.index(name)].tolist() for name in rna},
            'free_factor_delta_from_initial':{name:(counts[:,names.index(name)]-graph['initial_counts'][name]).tolist() for name in factors}},
        'callback':{'time':[entry['time'] for entry in hooks],
            'source_position_after':[entry['trsc_states_after']['SRSF6']['1']['position'] for entry in hooks],
            'source_restart_times':[entry['time'] for entry in hooks if entry['source_restart_branch_entered']]},
        'exact_source_counter_change_events':counter_events,'source_completion_reset_events':resets,
        'new_simulations':0,'extraction_script_SHA256':sha(__file__)}
    body=(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(body)>16384:raise ValueError('Compact plot-data cap')
    output=ROOT/'results/isosplicer_native_ssa_plot_data_v1.json'
    with output.open('xb') as handle:handle.write(body)
    assert sha(source_file)==engine['native_file_SHA256'] and sha(archive)==result['raw_archive']['SHA256']
    print(json.dumps({'bytes':len(body),'SHA256':sha(output),'stored_rows':len(times),'callbacks':len(hooks),'new_simulations':0}))


if __name__=='__main__':main()
