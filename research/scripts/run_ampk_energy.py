"""Prepare or separately run the derived ENERGY8 cross-solver reference."""
import argparse
import base64
import csv
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import sysconfig
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.ampk_energy import STATES,FLUXES,GROUPS,BINDING,METABOLISM,MATRIX,project,fluxes,rhs
from vhcell.ampk_cpu_contract import ReadOnlyReuseFinder,runtime_paths

CACHE=Path('/home/ubuntu/.cache/vhcell-ampk-recovery-v1')
PRIVATE=CACHE/'energy8_bdf_v1'
SCHEMA='ampk_energy8_bdf_reference_v1'
BOUNDS={'CPU_affinity':[0],'CPU_seconds':60,'child_wall_seconds':90,'whole_wall_seconds':120,
    'kill_after_seconds':5,'RSS_bytes':512*1024**2,'private_bytes':2*1024**2,
    'minimum_MemAvailable_bytes':6*1024**3,'minimum_root_free_bytes':1024**3,
    'project_cap_bytes':1024**3,'future_project_reserve_bytes':2*1024**2,
    'complete_code_phase_bytes':96*1024,'durable_raw_bytes':32*1024,'core_limits':[0,0]}
SOLVER={'method':'BDF','rtol':1e-9,'atol':1e-12,'first_step':1e-10}
CRITERIA={'absolute':1e-8,'relative':1e-5,'pool_absolute':1e-8,'pool_relative':1e-7,
    'state_floor':-1e-9,'ADP_minimum':0.,'identity_absolute':1e-12,'identity_relative':1e-10}
INPUTS=['scripts/run_ampk_energy.py','scripts/run_ampk_energy.sh','tests/test_ampk_energy.py',
    'tests/test_ampk_energy_driver.py','src/vhcell/ampk_energy.py','src/vhcell/__init__.py',
    'src/vhcell/ampk_cpu_contract.py','scripts/run_python.py','scripts/supervise_lm_payloads.py',
    'requirements.lock.txt','models/ampk_reference_v1.json','runs/ampk_reference_v1/tight.npz',
    'runs/ampk_reference_v1/summary.json','results/ampk_reference_saved_independent_review_v1.json',
    'results/ampk_exact_block_structure_v1.json','results/ampk_cpu_runtime_metadata_v2.json',
    'results/ampk_cpu_runtime_solver_overlay_v1.json','results/resource_budget_phase_v6.json',
    'docs/AMPK_ENERGY8_REFERENCE.md']
CODE_FILES=INPUTS[:4]+['src/vhcell/ampk_energy.py','docs/AMPK_ENERGY8_REFERENCE.md',
    'models/ampk_energy_draft_v1.json','models/ampk_energy_v1.json',
    'code_history/review_ampk_energy_v1_root.py','results/ampk_energy_root_review_v1.json',
    'code_history/review_ampk_energy_v1_metabolism.py','results/ampk_energy_prelaunch_independent_review_v1.json',
    'code_history/review_ampk_energy_saved_v1_metabolism.py','results/ampk_energy_saved_independent_review_v1.json',
    'runs/ampk_energy_v1/summary.json','runs/ampk_energy_v1_launch.json','runs/ampk_energy_v1_exit.json',
    'runs/ampk_energy_v1.log','runs/ampk_energy_v1_supervisor.log','results/ampk_energy_preservation_v1.json']
ACCEPTED={'models/ampk_reference_v1.json':'062a1b0b9d0b419e57fa71f990eedc2229105d2442be2e4e0cea375b95655dfa',
    'runs/ampk_reference_v1/tight.npz':'bcba67382d76d459b35a5fe7bcaf802a9f9e756d0bbcbe195b4111ee20bf4cb9',
    'runs/ampk_reference_v1/summary.json':'a0253467e7c11e62cc3e4c02a0ab35508ee7cdcf09816081ae07524590941a7f',
    'results/ampk_reference_saved_independent_review_v1.json':'fbcb80c62c216a9435bc7c585c06ee1ed1e7e40433dfe2e0e815061504b8fc5b',
    'results/ampk_exact_block_structure_v1.json':'f95efbd4be32c6b24975c6a154b72b822a8089e6fd4e5ee036763414c868d9bd'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def require_plan(plan,actual,expected):
    if (actual!=expected or plan.get('schema')!=SCHEMA or plan.get('status')!='FROZEN_ROOT_REVIEWED'
            or plan.get('bounds')!=BOUNDS or plan.get('solver')!=SOLVER or plan.get('criteria')!=CRITERIA
            or plan.get('run_directory')!='runs/ampk_energy_v1' or plan.get('private_prefix')!=str(PRIVATE)
            or plan.get('stdlib_root')!=sysconfig.get_path('stdlib')
            or plan.get('physical_units_assigned') is not False or plan.get('automatic_retries')!=0):
        raise ValueError('Exact frozen source-reduction scope required')


def source_profile():
    for n,h in ACCEPTED.items():
        if sha(ROOT/n)!=h:raise ValueError('Previously accepted artifact changed: '+n)
    native=read(ROOT/'models/ampk_reference_v1.json')['profile']
    proof=read(ROOT/'results/ampk_exact_block_structure_v1.json')
    assert proof['passed'] is True and proof['source_sha256']=='10650c457a45027f4f5342d79567ea6293f8f655238bf2e62debdfa110a49ac0'
    assert native['state_order']==['AMP','ADP','ATP','PCr','Ca','CaM','CaCaM','CaMKK','CaMKK_act','AMPK','pAMPK',
        'AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK','AMPKAR','pAMPKAR']
    assert native['basal_source_horizon']==1000.
    binding={k:native['nominal_parameters'][k] for k in BINDING}
    basal=native['metabolism']['metab_params_basal'];stress=native['metabolism']['metab_params_stress']
    assert set(basal)==set(METABOLISM) and set(stress)==set(METABOLISM)
    assert [k for k in basal if basal[k]!=stress[k]]==['kGly'] and stress['kGly']==basal['kGly']/100
    rename={'bAMP':'Lm','bADP':'Ld','bATP':'Lt'}
    for state,row in zip(STATES,MATRIX):
        assert {rename.get(f,f):c for f,c in zip(FLUXES,row) if c}==proof['energy_flux_rows'][state]
    for name,indices in zip(STATES,GROUPS):
        assert {native['state_order'][i]:1 for i in indices}==proof['energy_coordinates'][name]
    return {'binding':binding,'metabolism_basal':basal,'metabolism_stress':stress,
        'initial':project(list(native['initials'].values())),'stress_times':native['diagnostic_stress_times'],
        'basal_horizon':1000.,'projection_indices':[list(x) for x in GROUPS],
        'source_derivative_coefficients_sha256':proof['derivative_coefficients_sha256']}


def shared_metadata():
    packages=read(ROOT/'results/ampk_cpu_runtime_metadata_v2.json')['packages']
    return {name:packages[name] for name in ['numpy','scipy']}


def authenticate(plan):
    if set(plan['input_sha256'])!=set(INPUTS):raise ValueError('Complete exact dependency pins required')
    for name,digest in plan['input_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Energy input changed: '+name)
    if plan['profile']!=source_profile() or plan['read_only_reuse']!=shared_metadata():raise ValueError('Source projection/parameters/shared map changed')
    overlay=read(ROOT/'results/ampk_cpu_runtime_solver_overlay_v1.json')
    # Authenticate only the two reused numerical distributions, never JAX wheels.
    for name,p in plan['read_only_reuse'].items():
        info=Path(p['dist_info']);aggregate=hashlib.sha256()
        if sha(info/'METADATA')!=p['metadata_sha256'] or sha(info/'RECORD')!=p['record_sha256']:raise ValueError('Shared metadata changed')
        for relative,encoded,size in csv.reader((info/'RECORD').read_text().splitlines()):
            if not encoded:continue
            file=Path(p['site_root'])/relative;digest=bytes.fromhex(sha(file))
            if encoded!='sha256='+base64.urlsafe_b64encode(digest).rstrip(b'=').decode() or str(file.stat().st_size)!=size:raise ValueError('Shared numerical bytes changed')
            aggregate.update(relative.encode()+b'\0'+digest)
        if aggregate.hexdigest()!=overlay['read_only_reuse_verification'][name]['ordered_path_sha256_aggregate']:raise ValueError('Shared inventory changed')


def prepare(output):
    plan={'schema':SCHEMA,'status':'DRAFT_ROOT_REVIEW_REQUIRED','input_sha256':{n:sha(ROOT/n) for n in INPUTS},
        'profile':source_profile(),'read_only_reuse':shared_metadata(),'stdlib_root':sysconfig.get_path('stdlib'),
        'solver':SOLVER,'criteria':CRITERIA,'bounds':BOUNDS,'run_directory':'runs/ampk_energy_v1',
        'private_prefix':str(PRIVATE),'physical_units_assigned':False,'automatic_retries':0}
    authenticate(plan)
    with Path(output).open('x') as stream:json.dump(plan,stream,separators=(',',':'));stream.write('\n')
    print(json.dumps({'draft':str(output),'sha256':sha(output),'bytes':Path(output).stat().st_size}))


def compare_arrays(np,own,reference,gross_own=None,gross_reference=None):
    if own.shape!=reference.shape or not np.isfinite(own).all() or not np.isfinite(reference).all():raise ValueError('Finite matching arrays required')
    scale=np.maximum(abs(own),abs(reference)) if gross_own is None else np.maximum(gross_own,gross_reference)
    return float(np.max(abs(own-reference)/(1e-8+1e-5*scale)))


def run(protocol,expected,approvals):
    plan=read(protocol);require_plan(plan,sha(protocol),expected);authenticate(plan)
    if not sys.flags.no_site or not sys.dont_write_bytecode or resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Fresh-S-B/core0 worker required')
    for n,h in approvals.items():
        if sha(ROOT/n)!=h:raise ValueError('Approval changed')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    output=ROOT/plan['run_directory']
    if output.exists() or PRIVATE.exists():raise ValueError('Fresh once-only output/private required')
    output.mkdir(mode=0o700);PRIVATE.mkdir(mode=0o700);sys.pycache_prefix=str(PRIVATE/'pycache')
    os.environ.update({'TMPDIR':str(PRIVATE),'XDG_CACHE_HOME':str(PRIVATE)})
    result={'passed':False,'failure':None,'protocol_sha256':expected,'approval_sha256':approvals};started=time.monotonic();arrays={}
    try:
        if {'numpy','scipy'}&set(sys.modules):raise ValueError('Numerical packages imported before isolation')
        sys.path[:]=runtime_paths([],plan['stdlib_root']);sys.meta_path.insert(0,ReadOnlyReuseFinder(plan['read_only_reuse']))
        np=importlib.import_module('numpy');scipy=importlib.import_module('scipy');integrate=importlib.import_module('scipy.integrate')
        for name,module in [('numpy',np),('scipy',scipy)]:
            if not Path(module.__file__).is_relative_to(Path(plan['read_only_reuse'][name]['site_root'])/name):raise ValueError('Shared module origin changed')
            if module.__version__!=plan['read_only_reuse'][name]['version']:raise ValueError('Shared version changed')
        result.update({'versions':{'numpy':np.__version__,'scipy':scipy.__version__},'module_origins':{'numpy':np.__file__,'scipy':scipy.__file__}})
        p=plan['profile'];times=np.asarray(p['stress_times'],dtype=float);binding=p['binding']
        baseline=integrate.solve_ivp(lambda t,y:rhs(t,y,binding,p['metabolism_basal']),[0.,1000.],p['initial'],t_eval=[1000.],**SOLVER)
        result['basal_solver']={'success':baseline.success,'message':baseline.message,'nfev':baseline.nfev,'njev':baseline.njev,'nlu':baseline.nlu}
        if baseline.y.size:arrays['basal']=baseline.y[:,-1]
        if not baseline.success or baseline.y.shape!=(8,1):raise ValueError('Basal BDF solve failed')
        # Continue from OUR baseline. Native tight endpoints are comparison data only.
        stress=integrate.solve_ivp(lambda t,y:rhs(t,y,binding,p['metabolism_stress']),[0.,600.],baseline.y[:,-1].copy(),t_eval=times,**SOLVER)
        arrays.update({'stress':stress.y,'returned_times':stress.t,'times':times,'initial':np.asarray(p['initial'])})
        result['stress_solver']={'success':stress.success,'message':stress.message,'nfev':stress.nfev,'njev':stress.njev,'nlu':stress.nlu}
        if not stress.success or stress.y.shape!=(8,68) or not np.array_equal(stress.t,times):raise ValueError('Stress BDF solve failed')
        if baseline.y.dtype!=np.float64 or stress.y.dtype!=np.float64:raise ValueError('Float64 BDF states required')
        for label,states,metabolism in [('basal',arrays['basal'][:,None],p['metabolism_basal']),('stress',arrays['stress'],p['metabolism_stress'])]:
            observed=[fluxes(states[:,i],binding,metabolism) for i in range(states.shape[1])]
            for j,kind in enumerate(['net','positive','negative']):arrays[label+'_'+kind]=np.asarray([x[j] for x in observed]).T
        result['completed_solves']=2
    except Exception as error:result['failure']={'type':type(error).__name__,'message':str(error)}
    # Persist even invalid/nonfinite RETURNED arrays before any assessment.
    if arrays:
        buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);raw=buffer.getvalue()
        if len(raw)>32*1024:raise ValueError('Raw NPZ cap32KiB')
        path=output/'raw.npz'
        with path.open('xb') as stream:stream.write(raw)
        result['raw_artifact']={'path':str(path.relative_to(ROOT)),'bytes':len(raw),'sha256':sha(path)}
    if result['failure'] is None:
        try:
            native=np.load(ROOT/'runs/ampk_reference_v1/tight.npz',allow_pickle=False)
            if not np.array_equal(native['times'],times):raise ValueError('Native and derived time grids differ')
            projection=np.asarray([[1. if i in group else 0. for i in range(19)] for group in GROUPS])
            pairs=[(0,3),(1,4),(2,5),(24,),(25,),(26,),(27,),(28,)]
            maxima={}
            for phase in ['basal','stress']:
                states=arrays[phase];native_states=projection@native[phase]
                maxima[phase+'_state']=compare_arrays(np,states,native_states)
                def lump(kind):
                    values=native[phase+'_'+kind]
                    return np.asarray([sum(values[i] for i in group) for group in pairs])
                # Native binding gross activity sums all four original terms.
                native_gross=np.asarray([sum(abs(native[phase+'_positive'][i])+abs(native[phase+'_negative'][i]) for i in group) for group in pairs])
                own_net=arrays[phase+'_net'];own_gross=abs(arrays[phase+'_positive'])+abs(arrays[phase+'_negative'])
                if phase=='basal':own_net=own_net[:,0];own_gross=own_gross[:,0]
                maxima[phase+'_flux']=compare_arrays(np,own_net,lump('signed'),own_gross,native_gross)
            all_states=np.column_stack([np.asarray(p['initial']),arrays['basal'],arrays['stress']])
            domain={'minimum':float(all_states.min()),'ADP_minimum':float(all_states[1].min()),'PCr_minimum':float(all_states[3].min()),'PCr_maximum':float(all_states[3].max())}
            weights=np.asarray([[1,1,1,0,0,1,1,1],[0,0,0,0,1,1,1,1]],dtype=float)
            totals=weights@all_states;origin=weights@np.asarray(p['initial'])
            pool_error=float(np.max(abs(totals-origin[:,None])/(1e-8+1e-7*abs(origin[:,None]))))
            matrix=np.asarray(MATRIX,dtype=float);identity=0.
            for phase in ['basal','stress']:
                states=arrays[phase][:,None] if phase=='basal' else arrays[phase]
                for i in range(states.shape[1]):
                    direct=np.asarray(rhs(0.,states[:,i],binding,p['metabolism_basal' if phase=='basal' else 'metabolism_stress']))
                    activity=abs(arrays[phase+'_positive'][:,i])+abs(arrays[phase+'_negative'][:,i])
                    identity=max(identity,float(np.max(abs(direct-matrix@arrays[phase+'_net'][:,i])/(1e-12+1e-10*(abs(matrix)@activity)))))
            domain_ok=domain['minimum']>=-1e-9 and domain['ADP_minimum']>=0 and domain['PCr_minimum']>=-1e-9 and domain['PCr_maximum']<=p['metabolism_basal']['TCr']+1e-9
            result.update({'comparison_max_scaled':maxima,'domain':domain,'pool_max_scaled':pool_error,'RHS_matrix_max_scaled':identity,
                'own_basal_stress_copy_exact':bool(np.array_equal(arrays['stress'][:,0],arrays['basal'])),'no_clipping':True})
            result['passed']=max(maxima.values())<=1 and pool_error<=1 and identity<=1 and domain_ok and result['own_basal_stress_copy_exact']
            if not result['passed']:raise ValueError('Frozen cross-solver/domain/inventory criteria failed')
        except Exception as error:result.update({'passed':False,'failure':{'type':type(error).__name__,'message':str(error)}})
    try:
        authenticate(plan)
        if sha(protocol)!=expected:raise ValueError('Final protocol changed')
        for n,h in approvals.items():
            if sha(ROOT/n)!=h:raise ValueError('Final approval changed')
        result['all_pins_unchanged_after']=True
    except Exception as error:result.update({'passed':False,'integrity_error':str(error)})
    result['elapsed_seconds']=time.monotonic()-started
    body=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
    if len(body)>8192:raise ValueError('Compact summary cap8KiB')
    with (output/'summary.json').open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'summary_sha256':sha(output/'summary.json')}))
    return int(not result['passed'])


def launch(protocol,expected,approvals):
    """Reuse the accepted owned-process watchdog; no new supervisor machinery."""
    from supervise_lm_payloads import owned_descendants,supervised
    plan=read(protocol);require_plan(plan,sha(protocol),expected);authenticate(plan)
    if resource.getrlimit(resource.RLIMIT_CORE)!=(0,0):raise ValueError('Inherited core0 required')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    for n,h in approvals.items():
        if sha(ROOT/n)!=h:raise ValueError('Approval changed')
    launch_path=ROOT/'runs/ampk_energy_v1_launch.json';log=ROOT/'runs/ampk_energy_v1.log';exit_path=ROOT/'runs/ampk_energy_v1_exit.json'
    bootstrap=CACHE/'energy8_bootstrap_not_used'
    if any(p.exists() or p.is_symlink() for p in [PRIVATE,ROOT/plan['run_directory'],launch_path,log,exit_path,bootstrap]):raise ValueError('Fresh once-only paths required')
    peak=[0];last=[-1.];snapshot=[{}]
    def bytes_at(path):
        if not path.exists():return 0,0
        paths=[path]+list(path.rglob('*'))
        if any(p.is_symlink() or p.stat().st_uid!=os.getuid() for p in paths):raise ValueError('Owned cache without symlinks required')
        return sum(p.stat().st_size for p in paths if p.is_file()),sum(p.stat().st_blocks*512 for p in paths)
    def code_bytes():return sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())
    def probe():
        rss=0
        for pid in [os.getpid()]+[p['pid'] for p in owned_descendants()]:
            try:rss+=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (FileNotFoundError,ProcessLookupError):pass
        peak[0]=max(peak[0],rss)
        if rss>512*1024**2:raise RuntimeError('Aggregate RSS cap512MiB')
        now=time.monotonic()
        if now-last[0]>.5:
            memory=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
            joint=bytes_at(CACHE);private=bytes_at(PRIVATE);code=code_bytes();raw_path=ROOT/plan['run_directory']/'raw.npz';raw=raw_path.stat().st_size if raw_path.exists() else 0
            project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
            remaining=(96*1024-code)+(32*1024-raw)
            if (memory<6*1024**3 or max(joint)>512*1024**2 or max(private)>2*1024**2 or code>96*1024 or raw>32*1024
                    or project+2*1024**2+remaining>=1024**3 or free-(512*1024**2-joint[1])-2*1024**2<=1024**3):raise RuntimeError('Registered resource/output/project floor')
            if sha(protocol)!=expected:raise RuntimeError('Protocol changed')
            for n,h in approvals.items():
                if sha(ROOT/n)!=h:raise RuntimeError('Approval changed')
            snapshot[0]={'MemAvailable_bytes':memory,'root_free_bytes':free,'project_bytes':project,'code_bytes':code,
                'raw_bytes':raw,'joint_cache_logical_allocated':joint,'private_logical_allocated':private,'remaining_reserved_bytes':remaining};last[0]=now
    flags=['-S','-B','-X','pycache_prefix='+str(bootstrap)]
    command=['/usr/bin/timeout','--signal=TERM','--kill-after=5s','90s',sys.executable,*flags,
        str(ROOT/'scripts/run_python.py'),*flags,str(ROOT/'scripts/run_ampk_energy.py'),
        '--run',protocol,'--sha256',expected]
    for label,(name,digest) in zip(['root','peer'],approvals.items()):command += ['--'+label+'-review',name,'--'+label+'-review-sha256',digest]
    probe()
    with launch_path.open('x') as stream:json.dump({'command':command,'pid':os.getpid(),'protocol_sha256':expected,
        'approval_sha256':approvals,'input_sha256':plan['input_sha256'],'resources_before':snapshot[0],
        'core_limits':[0,0],'child_wall_seconds':90,'whole_wall_seconds':120,'code_phase_files':CODE_FILES},stream,separators=(',',':'));stream.write('\n')
    try:result=supervised(command,log,wall_seconds=90,grace_seconds=5,probe=probe,log_cap=4096)
    except Exception as error:result={'passed':False,'supervision_error':type(error).__name__+': '+str(error)}
    try:
        authenticate(plan)
        if sha(protocol)!=expected:raise ValueError('Final protocol changed')
        for n,h in approvals.items():
            if sha(ROOT/n)!=h:raise ValueError('Final approval changed')
        last[0]=-1.;probe();summary=ROOT/plan['run_directory']/'summary.json'
        if read(summary)['passed'] is not True:raise ValueError('Cross-solver criteria did not pass')
        result.update({'all_pins_unchanged_after':True,'summary_sha256':sha(summary)})
    except Exception as error:result.update({'passed':False,'integrity_or_assessment_error':str(error)})
    result.update({'protocol_sha256':expected,'approval_sha256':approvals,'launch_sha256':sha(launch_path),
        'resources_after':snapshot[0],'aggregate_RSS_peak_bytes':peak[0],'core_limits':[0,0]})
    body=(json.dumps(result,indent=2)+'\n').encode()
    if len(body)>8192 or code_bytes()+len(body)>96*1024:raise ValueError('Exit/code phase cap')
    with exit_path.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'exit_sha256':sha(exit_path)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run');parser.add_argument('--sha256');parser.add_argument('--launch',action='store_true')
    for name in ['root-review','root-review-sha256','peer-review','peer-review-sha256']:parser.add_argument('--'+name)
    args=parser.parse_args()
    if args.prepare:prepare(args.prepare)
    elif all([args.run,args.sha256,args.root_review,args.root_review_sha256,args.peer_review,args.peer_review_sha256]):
        approvals={args.root_review:args.root_review_sha256,args.peer_review:args.peer_review_sha256}
        if args.launch:raise SystemExit(launch(args.run,args.sha256,approvals))
        raise SystemExit(run(args.run,args.sha256,approvals))
    else:parser.error('Preparation or separately reviewed run required')
