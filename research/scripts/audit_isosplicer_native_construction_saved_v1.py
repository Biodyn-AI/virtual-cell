"""Independent retained-file review: clean h5py reader, never LM/gene/SSA.

Run with the already validated isolated h5py path and no native loader path.
Expected matrices are assembled here directly from accepted dry reaction rows;
no producer construction/comparison helper or source function is imported.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for body in iter(lambda:handle.read(65536),b''):checksum.update(body)
    return checksum.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if os.environ.get('LD_LIBRARY_PATH'):raise RuntimeError('No native LM loader path in independent reader')
    import numpy as np
    import h5py
    assert np.__version__=='2.4.6' and h5py.__version__=='3.16.0' and h5py.version.hdf5_version=='2.0.0'
    assert not any(name in sys.modules for name in ['lm','_pythonlm','pyLM'])
    assert 'libhdf5_serial' not in Path('/proc/self/maps').read_text()
    summary=ROOT/'results/isosplicer_native_construction_v1.json'
    assert sha(summary)=='abfe4cc2bffbce53ecca604cd4f71e6171eb53f9cf52194fc80677d87e283781'
    result=read(summary);assert result['passed'] and result['SSA_calls']==0
    protocol=ROOT/'models/isosplicer_native_construction_protocol_v1.json'
    assert sha(protocol)==result['protocol_SHA256']
    plan=read(protocol);assert plan['SSA_authorized'] is False and plan['native_construction_and_save_authorized'] is True
    for name,value in plan['input_sha256'].items():assert sha(ROOT/name)==value,name
    for name,value in plan['extra_runtime_files'].items():assert sha(name)==value,name
    borrowed_count=0
    for name,expected in plan['borrowed_runtime_trees'].items():
        directory=Path(name);assert directory.is_dir() and not directory.is_symlink()
        checksum=hashlib.sha256();n=b=0
        for item in sorted(directory.rglob('*')):
            assert not item.is_symlink()
            if not item.is_file():continue
            size=item.stat().st_size;n+=1;b+=size
            checksum.update((json.dumps([str(item.relative_to(directory)),size,sha(item)],separators=(',',':'))+'\n').encode())
        assert expected=={'files':n,'bytes':b,'SHA256':checksum.hexdigest()},name
        borrowed_count+=n
    compat=read(ROOT/'models/isosplicer_lm_pylm_compat_protocol_v2.json')
    for name,row in compat['actual_runtime_files'].items():assert Path(name).stat().st_size==row['bytes'] and sha(name)==row['SHA256'],name
    for name,value in compat['source_SHA256'].items():assert sha(name)==value,name
    private=Path(result['private_prefix']);dry=read(ROOT/'results/isosplicer_dry_v1.json')['records']
    for name,row in result['private_artifacts'].items():assert Path(name).stat().st_size==row['bytes'] and sha(name)==row['sha256'],name
    preservation=read(ROOT/'results/isosplicer_native_construction_raw_preservation_v1.json')
    # Accept the producer's ledger schema only to locate preserved copies;
    # authenticate every original separately through the summary above.
    saved=ROOT/'artifacts/isosplicer_native_construction_v1_saved'
    originals=[p for p in private.iterdir() if p.is_file() and not p.is_symlink()]
    for item in originals:assert (saved/item.name).read_bytes()==item.read_bytes(),item.name
    names=dry['species_in_source_order'];index={name:i for i,name in enumerate(names)}
    reactions=dry['effective_reactions'];n,m=len(names),len(reactions);assert (n,m)==(75,82)
    S=np.zeros((n,m),dtype='<i4');D=np.zeros((n,m),dtype='<u4');types=[];rates=[]
    for r,reaction in enumerate(reactions):
        values=[]
        for side in ['reactant','product']:
            value=reaction[side]
            values.append([] if value=='' else [value] if isinstance(value,str) else list(value))
        left,right=values
        types.append(0 if not left else 1 if len(left)==1 else 3 if len(set(left))==1 else 2)
        rates.append(reaction['rate'])
        for name,count in Counter(left).items():S[index[name],r]-=count;D[index[name],r]=1
        for name,count in Counter(right).items():S[index[name],r]+=count
    expected={'initial':np.array([dry['initial_counts'][name] for name in names],dtype='<u4'),
              'types':np.array(types,dtype='<u4'),'S':S,'D':D}
    with h5py.File(private/'SRSF6.lm','r') as file:
        group=file['Model/Reaction'];actual={key:group[name][...] for key,name in {
            'initial':'InitialSpeciesCounts','types':'ReactionTypes','S':'StoichiometricMatrix','D':'DependencyMatrix','rates':'ReactionRateConstants'}.items()}
        for key,array in expected.items():assert actual[key].dtype==array.dtype and actual[key].shape==array.shape and actual[key].tobytes()==array.tobytes(),key
        values=actual['rates'];assert values.dtype==np.dtype('<f8') and values.shape==(82,10)
        assert values[:,0].tobytes()==np.asarray(rates,dtype='<f8').tobytes() and np.isnan(values[:,1:]).all()
        for key,value in [('numberSpecies',75),('numberReactions',82)]:
            attr=np.asarray(group.attrs[key]);assert attr.dtype==np.dtype('<u4') and attr.shape==(1,) and attr.item()==value
        metadata=file['Parameters/SpeciesNames'];assert metadata.shape==(75,1) and metadata.asstr()[...].reshape(-1).tolist()==names
        assert h5py.check_string_dtype(metadata.dtype).encoding=='utf-8'
        assert not file['Parameters'].attrs and 'speciesNames' not in file['Parameters'] and not list(file.get('Simulations',{}))
    with np.load(private/'native_operator.npz',allow_pickle=False) as cache:
        assert set(cache.files)==set(actual)
        for key,array in actual.items():assert cache[key].dtype==array.dtype and cache[key].shape==array.shape and cache[key].tobytes()==array.tobytes()
    graph=read(private/'python_graph.json')
    assert graph['species']==names and graph['particle_map']==dry['one_based_particle_map'] and graph['initial_counts']==dry['initial_counts']
    assert graph['reactions']==[[r['reactant'],r['product'],r['rate']] for r in reactions]
    assert graph['volume'] is None and graph['native_solver_calls']==0
    assert set(graph['parameters_actual'])==set(dry['parameters_actual'])
    assert all(float(value).hex()==float(dry['parameters_actual'][key]).hex() for key,value in graph['parameters_actual'].items())
    assert graph['construction_evidence']['read_excel_calls']==[plan['workbook']]*2
    engine=read(private/'engine.json');assert engine['passed'] and engine['SSA_calls']==0 and sha(private/'SRSF6.lm')==engine['native_file_SHA256']
    providers={};mapped=[]
    for phase in ['mapped_before','mapped_after']:
        obs=engine[phase];assert not obs['transient_IPC']
        mapped.append(len(obs['ELF_files']))
        for name,row in obs['ELF_files'].items():
            p=Path(name);st=p.stat();assert (st.st_ino,os.major(st.st_dev),os.minor(st.st_dev))==(row['inode'],row['device_major'],row['device_minor'])
            assert st.st_size==row['bytes'] and sha(p)==row['sha256'],name
            if 'libhdf5' in p.name:
                pin=compat['actual_runtime_files'][name];assert pin['SHA256']==row['sha256'] and pin['bytes']==row['bytes'];providers[name]=row['sha256']
    assert len(providers)==4
    assert all(engine['mapped_after']['ELF_files'][name]==row for name,row in engine['mapped_before']['ELF_files'].items())
    assert all(not entry['result']['owned_descendants_remaining_at_exit'] for entry in result['commands'])
    receipt={'schema':'vhcell.isosplicer_native_construction_saved_independent_review.v1','passed':True,
        'reviewer':'/root/research_architecture','summary_SHA256':sha(summary),'protocol_SHA256':sha(protocol),
        'method':'Independent Counter/matrix assembly and exact byte/dtype/raw HDF5 checks in clean h5py process; no producer comparison helpers/source functions or engine rerun.',
        'authenticated_project_pins':len(plan['input_sha256']),'borrowed_trees':13,'borrowed_files':borrowed_count,
        'runtime_files':len(compat['actual_runtime_files']),'source_files':len(compat['source_SHA256']),
        'species':n,'reactions':m,'all_initial_types_rates_S_D_exact':True,'unused_NaN_rate_slots':82*9,
        'source_parameters_exact_binary64':len(graph['parameters_actual']),'actual_source_workbook_reads':2,
        'UTF8_names_shape':[75,1],'simulation_groups':0,'SSA_calls_in_original_and_review':0,
        'preserved_files_match_originals':len(originals),'mapped_ELF_counts':mapped,'HDF5_provider_SHA256':providers,
        'owned_descendants_reported_remaining':0,'audit_script_SHA256':sha(__file__),
        'limits':'Construction/save agreement only; no source hook/native gene trajectory/isoform distribution or physiological validation. Python package origins passed producer guards; saved ELF/tree bytes were independently checked.'}
    output=ROOT/'results/isosplicer_native_construction_saved_independent_review_v1.json'
    with output.open('x') as handle:handle.write(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'passed':True,'receipt_SHA256':sha(output),'species':n,'reactions':m,'preserved_files':len(originals)}))


if __name__=='__main__':main()
