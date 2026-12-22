"""Independent read-only audit of retained toy files; never import native LM.

Run only with the existing separately validated h5py reader. This records the
original overall failure separately from successful retained-data checks.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys

ROOT=Path('/home/ubuntu/virtual-human-cell')
EXPECTED_PROTOCOL='d0ddcfd0d00d80c164a1d455ef300f3c4bd93002e6a7376da1b9f0b9f7dd82c0'
EXPECTED_FAILURE='b20d8429e02d0020c260fc7a21a2e4b3a1fb0b4edf8fd01f764dc039e80453e7'
CASES=['repeat_a','repeat_b','view','refresh0','refresh1','baseline','crossing','horizon_before','horizon_equal','horizon_after']


def sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for body in iter(lambda:handle.read(1024**2),b''):checksum.update(body)
    return checksum.hexdigest()


def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,)*2)
    if os.environ.get('LD_LIBRARY_PATH'):raise ValueError('Native loader path forbidden in reader')
    import h5py
    import numpy as np
    assert h5py.__version__=='3.16.0' and h5py.version.hdf5_version=='2.0.0' and np.__version__=='2.4.6'
    protocol_path=ROOT/'models/isosplicer_lm_conformance_protocol_v1.json';failure_path=ROOT/'results/isosplicer_lm_conformance_v1.json'
    assert sha(protocol_path)==EXPECTED_PROTOCOL and sha(failure_path)==EXPECTED_FAILURE
    protocol=json.loads(protocol_path.read_text());failure=json.loads(failure_path.read_text())
    assert failure['passed'] is False
    for path,expected in protocol['input_sha256'].items():assert sha(ROOT/path)==expected,path
    for group in ['runtime','reader']:
        for path,row in protocol[group]['files_sha256'].items():
            metadata=Path(path).stat();assert sha(path)==row['sha256'] and metadata.st_size==row['bytes'],path
            if 'inode' in row:assert (metadata.st_ino,os.major(metadata.st_dev),os.minor(metadata.st_dev))==(row['inode'],row['device_major'],row['device_minor'])
    for path,row in failure['private_artifacts'].items():assert sha(path)==row['sha256'] and Path(path).stat().st_size==row['bytes'],path
    scratch=Path(failure['private_prefix']);engine=json.loads((scratch/'engine.json').read_text())
    assert engine['passed'] is True and list(engine['cases'])==CASES
    tau=engine['tau'];assert 0<tau<5
    boundaries=[math.nextafter(tau,-math.inf),tau,math.nextafter(tau,math.inf)]
    facts={};arrays={};attrs={}
    for name in CASES:
        item=engine['cases'][name];callback=item['callback'];path=scratch/(name+'.lm')
        assert sha(path)==item['sha256'] and path.stat().st_size==item['bytes']
        assert callback['begin_calls']==callback['end_calls']==1 and callback['error'] is None
        assert callback['begin_counts']==[0]*4
        maximum=boundaries[CASES[-3:].index(name)] if name in CASES[-3:] else 5.
        limited=name in ['baseline','crossing','horizon_after']
        with h5py.File(path,'r') as file:
            model=file['Model/Reaction'];group=file['Simulations/0000001']
            attributes={}
            for key,expected in [('numberSpecies',4),('numberReactions',2)]:
                value=model.attrs[key];assert isinstance(value,np.ndarray) and value.shape==(1,) and value.dtype.str=='<u4' and value.item()==expected
                attributes[key]={'shape':list(value.shape),'dtype':value.dtype.str,'value':value.item()}
            assert np.array_equal(model['InitialSpeciesCounts'][...],np.zeros(4,dtype=np.uint32)) and model['InitialSpeciesCounts'].dtype.str=='<u4'
            assert model['ReactionTypes'].dtype.str=='<u4' and model['ReactionTypes'][...].tolist()==[0,1]
            rates=model['ReactionRateConstants'][...];assert rates.dtype.str=='<f8' and rates.shape==(2,10) and rates[:,0].tolist()==[10.,100.] and np.isnan(rates[:,1:]).all()
            assert model['StoichiometricMatrix'].dtype.str=='<i4' and model['StoichiometricMatrix'][...].tolist()==[[1,0],[0,-1],[0,1],[0,0]]
            assert model['DependencyMatrix'].dtype.str=='<u4' and model['DependencyMatrix'][...].tolist()==[[0,0],[0,1],[0,0],[0,0]]
            assert 'SpeciesNames' not in file['Parameters'] and 'SpeciesNames' not in file['Parameters'].attrs
            parameters={key:(value.decode() if isinstance(value,bytes) else str(value)) for key,value in file['Parameters'].attrs.items()}
            expected={'seed':'20261117','maxSteps':'1' if name in CASES[5:] else '1000','maxTime':str(maximum),'writeInterval':'0.05','hookInterval':str(tau/4) if name in CASES[6:] else '0.01'}
            assert all(parameters[key]==value for key,value in expected.items()),(name,parameters,expected)
            counts=group['SpeciesCounts'][...];times=group['SpeciesCountTimes'][...]
            assert counts.dtype.str=='<i4' and counts.ndim==2 and counts.shape[1]==4 and times.dtype.str=='<f8' and times.shape==(counts.shape[0],)
            assert (counts>=0).all() and (counts[:,0]<=1000).all() and np.isfinite(times).all() and (np.diff(times)>0).all()
            assert counts[0].tolist()==[0]*4 and times[0]==0 and counts[-1].tolist()==callback['end_counts']
            assert (np.diff(counts[:,[0,2,3]],axis=0)>=0).all() and (np.diff(counts[:,1]+counts[:,2])>=0).all() and ((counts[:,1]+counts[:,2])<=1).all()
            assert set(counts[:,3].tolist())<=({0,17} if name=='view' else {0})
            if name not in ['refresh0','refresh1']:assert (counts[:,1:3]==0).all()
            endpoint=tau if limited else maximum
            expected_times=[0.]+[index*.05 for index in range(1,102) if index*.05<=endpoint+1e-9]
            if limited:expected_times.append(tau)
            assert len(times)==len(expected_times) and np.max(np.abs(times-np.array(expected_times)))<1e-12
            arrays[name]=(counts.copy(),times.copy());attrs[name]=attributes
            facts[name]={'rows':int(len(times)),'end_counts':counts[-1].tolist(),'last_time':float(times[-1]),'hooks':len(callback['hooks']),'file_SHA256':item['sha256']}
        assert all(0<hook['time']<maximum for hook in callback['hooks'])
    assert arrays['repeat_a'][0].tobytes()==arrays['repeat_b'][0].tobytes() and arrays['repeat_a'][1].tobytes()==arrays['repeat_b'][1].tobytes()
    assert engine['cases']['repeat_a']['callback']==engine['cases']['repeat_b']['callback']
    assert facts['view']['end_counts'][3]==17
    assert facts['refresh0']['end_counts'][1:3]==[1,0] and facts['refresh1']['end_counts'][1:3]==[0,1]
    assert engine['cases']['refresh0']['callback']['hooks'][0]==engine['cases']['refresh1']['callback']['hooks'][0]
    crossing=engine['cases']['crossing']['callback']['hooks'];assert len(crossing)==1 and crossing[0]['time'].hex()==tau.hex()
    assert [facts[name]['end_counts'][0] for name in CASES[-3:]]==[0,0,1]
    assert [facts[name]['hooks'] for name in CASES[-3:]]==[0,0,1]
    for path,row in engine['loaded_ELF_files_before_cases'].items():
        assert engine['loaded_ELF_files_after_cases'][path]==row
    for path,row in engine['loaded_ELF_files_after_cases'].items():assert sha(path)==row['sha256'] and Path(path).stat().st_size==row['bytes']
    remaining=[]
    for command in failure['commands']:
        for row in command['result']['owned_processes']:
            path=Path('/proc')/str(row['pid'])/'stat'
            if path.exists() and int(path.read_text().rpartition(') ')[2].split()[19])==row['starttime']:remaining.append(row['pid'])
    assert not remaining
    assert not any(name in sys.modules for name in ['lm','_pythonlm','pyLM'])
    for path,row in failure['private_artifacts'].items():assert sha(path)==row['sha256'],path
    result={'schema':'vhcell.lm_retained_conformance_independent_review.v1','saved_data_checks_passed':True,'original_overall_passed':False,
        'original_failure_SHA256':EXPECTED_FAILURE,'protocol_SHA256':EXPECTED_PROTOCOL,'audit_source_SHA256':sha(__file__),
        'attribute_cardinality':attrs,'ten_HDF5_case_facts':facts,'tau':tau,'independent_horizon_events':[0,0,1],
        'seed_numeric_arrays_bitwise_equal':True,'loaded_engine_ELF_overlap_unchanged':True,'remaining_owned_PID_identities':remaining,
        'input_pins':len(protocol['input_sha256']),'runtime_files':len(protocol['runtime']['files_sha256']),'reader_files':len(protocol['reader']['files_sha256']),
        'reader_h5py_version':h5py.__version__,'reader_HDF5_version':h5py.version.hdf5_version,'native_engine_or_SSA_reruns_by_auditor':0,
        'original_reported_post_auth_WORK_CPU_seconds':failure['aggregate_CPU_seconds'],
        'scope':'Independent read-only saved-file checks pass; original overall conformance remains failed at decoder. No biological, splicing, historical-engine or SSA-distribution validation claim.'}
    output=ROOT/'results/isosplicer_lm_conformance_saved_independent_review_v1.json'
    with output.open('x') as handle:handle.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'saved_data_checks_passed':True,'original_overall_passed':False,'receipt':str(output),'SHA256':sha(output)}))


if __name__=='__main__':main()
