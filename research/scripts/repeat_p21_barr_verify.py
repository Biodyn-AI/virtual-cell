"""Independently execute the authors' SBML export using native RoadRunner CVODE."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def verify(folder):
    source_dir=folder.parent/'sources_followup/barr_model';sys.path.insert(0,str(source_dir/'runtime'))
    import roadrunner
    xml=source_dir/'Barr2017_DynamicsOfP21_SBML.xml';xml_hash=json.loads((source_dir/'sources.json').read_text())['files'][xml.name]['sha256']
    if digest(xml)!=xml_hash:raise ValueError('Different SBML')
    r=roadrunner.RoadRunner(str(xml));r.integrator.relative_tolerance=1e-7;r.integrator.absolute_tolerance=1e-9;r.integrator.maximum_num_steps=100000
    keys=['[tP21]','[P53]','[Dna]'];worst={k:0. for k in ('p21','p53','dna','ablated')};crossings=0
    with np.load(folder/'native.npz') as lib:
        for i,(age,index) in enumerate(zip(lib['age'],lib['dose'],strict=True)):
            r.resetAll();time=0.
            def advance(n):
                nonlocal time
                stop=time+60*n
                trajectory=np.asarray(r.simulate(time,stop,n+1,keys)).copy();time=stop
                return trajectory[1:]
            if age:advance(int(age))
            r['[Dam]']=r['[Dam]']+(0.,.1,1.)[index];history=advance(16)
            # Both six-hour continuations must start from the identical SBML state.
            state=r.saveStateS();held_clock=time
            path=np.vstack([history,advance(6)])
            r.loadStateS(state);time=held_clock;r['kDeP21aRc']=0.;ablated=advance(6)[-1,0]
            for name,seen,target in [('p21',path[:,0],lib['p21'][i]),('p53',path[:,1],lib['p53'][i]),('dna',path[:,2],lib['dna'][i]),('ablated',ablated,lib['ablated'][i])]:
                worst[name]=max(worst[name],float(np.max(abs(seen-target))));np.testing.assert_allclose(seen,target,atol=1e-4,rtol=1e-4,err_msg=f'{name} age {age}, input {index}')
            crossings+=int(path[0,-1]<1<=path[-1,-1])
    save_json(folder/'native_verified.json',dict(native=digest(folder/'native.npz'),original_sbml=xml_hash,version=roadrunner.__version__,origins=21,hours=22,s_phase_crossings=crossings,maximum_absolute_difference=worst))
    print(worst,flush=True)


if __name__=='__main__':verify(Path(sys.argv[1]))
