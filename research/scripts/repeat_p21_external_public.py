"""Queue the two unchanged public tabular engines after the earlier reserved optical comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from repeat_p21_cross_sectional_public import sha


def dispatch(folder, physical):
    f87=folder.parent/'cross_sectional_87/public/complete.json'
    while not f87.is_file():
        time.sleep(20)
    cache_info=physical/'f76_fast_original/hydrated_originals.json'
    cache=Path(json.loads(cache_info.read_text())['directory'])
    if (cache/'cache_verification.json').read_bytes() != cache_info.read_bytes():
        raise ValueError('Different original public model cache')
    runner=Path(__file__).with_name('repeat_p21_cross_sectional_public.py')
    stage=folder/'public';stage.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',
        MKL_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0',HF_HUB_CACHE=str(cache/'hub'),
        HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(cache/'runtime'),
        VCELL_JOB_LOCK='/tmp/vcell-kumo-erk-resident-footprint.lock')
    records={}
    for site in ('zurich','harvard'):
        for engine in ('kumo_medium','tabicl'):
            basename=site+'_'+engine
            side=stage/(basename+'.json');bank=stage/(basename+'.npz')
            if not side.is_file():
                guard=stage/(basename+'_footprint.json')
                with (stage/(basename+'.log')).open('ab') as log:
                    subprocess.run([sys.executable,str(physical/'guard_job.py'),'1.5',str(guard),'/usr/bin/nice','-n','10',
                        sys.executable,'-u',str(runner),'run',str(folder),str(physical),engine,site],
                        env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            meta=json.loads(side.read_text())
            if sha(bank)!=meta['output'] or sha(folder/(site+'_packet.npz'))!=meta['packet']:
                raise ValueError(basename)
            records[basename]=sha(side)
    (stage/'complete.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__ == '__main__':
    dispatch(Path(sys.argv[1]),Path(sys.argv[2]))
