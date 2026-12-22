#!/usr/bin/env python3
"""Prepare, or separately authorize, data-only LM dependency acquisition.

The only external executable used while staging is the pinned host dpkg-deb
decompressor. Package binaries, setup.py, pip, CMake and imported package code
are never executed. Native links are inventory records, never filesystem links.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile

ROOT = Path('/home/ubuntu/virtual-human-cell')
MIB = 1024**2
GIB = 1024**3
SOURCE_RECEIPT = 'results/isosplicer_lm_source_stage_v1.json'
PYTHON_RECEIPT = 'results/isosplicer_lm_python_dependencies_v1.json'
NATIVE_RECEIPT = 'results/isosplicer_lm_native_dependencies_v1.json'
NOTICE_RECEIPT = 'results/isosplicer_lm_python_notice_amendment_v2.json'


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(MIB), b''): checksum.update(chunk)
    return checksum.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def require_frozen(plan, actual, expected):
    if (actual != expected or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or plan.get('action') != 'acquire_unpack_inventory_only'):
        raise ValueError('Frozen root-reviewed data-only protocol/hash required')


def safe_path(name, allow_root=False):
    if (not isinstance(name,str) or not name or name.startswith('/') or '\\' in name or '\0' in name
            or '..' in PurePosixPath(name).parts): raise ValueError('Unsafe archive path')
    normalized = str(PurePosixPath(name))
    if normalized == '.' and not allow_root: raise ValueError('Root cannot be a regular member')
    return normalized


class ReserveBudget:
    """Reservations upper-bound actual writes, including bounded child logs."""
    def __init__(self, maximum, group_caps, initial=0, live_check=lambda:None, network_cap=48*MIB,reserve_check=lambda n:None):
        self.maximum=maximum; self.group_caps=group_caps; self.total=initial
        self.groups={key:0 for key in group_caps};self.live_check=live_check
        self.network_cap=network_cap;self.network_bytes=0;self.lock=threading.RLock()
        self.reserve_check=reserve_check
    def check(self): self.live_check()
    def reserve(self, count, group=None):
        if type(count) is not int or count < 0: raise ValueError('Nonnegative exact byte reservation required')
        with self.lock:
            self.check()
            self.reserve_check(count)
            if self.total+count>self.maximum:raise RuntimeError('Combined private-file phase cap')
            if group is not None and (group not in self.groups or self.groups[group]+count>self.group_caps[group]):
                raise RuntimeError('Private '+str(group)+' archive/expansion cap')
            self.total+=count
            if group is not None:self.groups[group]+=count
    def received(self,count):
        with self.lock:
            if self.network_bytes+count>self.network_cap:raise RuntimeError('Payload HTTP-body byte cap')
            self.network_bytes+=count


def download_payload(artifact, target, budget, opener=urlopen):
    parsed=urlparse(artifact['url'])
    if parsed.scheme!='https' or parsed.hostname not in ['archive.ubuntu.com','security.ubuntu.com','files.pythonhosted.org']:
        raise ValueError('Unapproved publisher URL')
    expected=artifact['bytes'];expected_sha=artifact['SHA256']
    if artifact['kind'] not in ['deb','wheel']:raise ValueError('Registered artifact kind required')
    group='native' if artifact['kind']=='deb' else 'wheel'
    if type(expected) is not int or expected<=0 or len(expected_sha)!=64 or any(x not in '0123456789abcdef' for x in expected_sha):
        raise ValueError('Exact publisher size/hash required')
    budget.check()
    request=Request(artifact['url'],headers={'User-Agent':'vhcell-reviewed-data-only-stage','Accept-Encoding':'identity'})
    with opener(request,timeout=20) as response:
        if response.status!=200 or response.url!=artifact['url'] or int(response.headers.get('Content-Length','-1'))!=expected:
            raise ValueError('Publisher URL/status/exact Content-Length changed')
        budget.reserve(expected,group);checksum=hashlib.sha256();written=0
        with Path(target).open('xb') as handle:
            os.chmod(target,0o600)
            while True:
                budget.check();chunk=response.read(min(65536,expected+1-written))
                if not chunk:break
                budget.received(len(chunk));written+=len(chunk)
                if written>expected:raise ValueError('Publisher payload exceeded exact length')
                handle.write(chunk);checksum.update(chunk)
        if written!=expected or checksum.hexdigest()!=expected_sha:raise ValueError('Publisher payload size/SHA256 mismatch; partial preserved')
    return {'bytes':written,'SHA256':checksum.hexdigest(),'publisher_authenticated':True}


def destination(root, name, directory=False):
    normalized=safe_path(name,allow_root=directory);target=root/normalized
    if not target.resolve().is_relative_to(root.resolve()):raise ValueError('Archive leaves private destination')
    current=root
    for part in PurePosixPath(normalized).parts:
        current=current/part
        if current.is_symlink():raise ValueError('Existing symlink cannot redirect staging')
    return target


def write_regular(root,name,source,size,budget,group):
    if type(size) is not int or size<0:raise ValueError('Exact nonnegative member size required')
    target=destination(root,name);budget.reserve(size,group)
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    checksum=hashlib.sha256();remaining=size
    with target.open('xb') as output:
        target.chmod(0o600)
        while remaining:
            budget.check();chunk=source.read(min(65536,remaining))
            if not chunk:raise ValueError('Truncated member; partial preserved')
            output.write(chunk);checksum.update(chunk);remaining-=len(chunk)
        if source.read(1):raise ValueError('Member exceeds declared uncompressed size')
    return checksum.hexdigest()


def is_notice(path):
    name=PurePosixPath(path).name.lower()
    return any(word in name for word in ['license','licence','copying','copyright','ofl','authors'])


class BoundedReader:
    def __init__(self,stream,maximum):self.stream=stream;self.maximum=maximum;self.total=0
    def read(self,size=-1):
        count=min(size,self.maximum+1-self.total) if size>=0 else self.maximum+1-self.total
        value=self.stream.read(count);self.total+=len(value)
        if self.total>self.maximum:raise RuntimeError('Decompressed tar-stream cap')
        return value


def unpack_native_tar(stream,root,budget):
    root.mkdir(parents=True,exist_ok=True,mode=0o700);records=[];seen=set()
    reader=BoundedReader(stream,128*MIB)
    with tarfile.open(fileobj=reader,mode='r|') as archive:
        for member in archive:
            budget.check()
            if len(records)>=20000:raise ValueError('Native archive entry-count cap')
            name=safe_path(member.name,allow_root=member.isdir())
            if name in seen and not member.isdir():raise ValueError('Duplicate native payload path')
            seen.add(name)
            if member.size<0 or member.sparse is not None or any('sparse' in x.lower() for x in member.pax_headers):
                raise ValueError('Sparse/negative native member unsupported')
            item={'path':name,'bytes':member.size,'original_mode':member.mode}
            if member.isdir():
                target=destination(root,name,directory=True);target.mkdir(parents=True,exist_ok=True,mode=0o700)
                item['kind']='directory'
            elif member.issym() or member.islnk():
                # Even absolute/escaping targets remain inert text. No links or
                # relocations are created until a separate reviewed build plan.
                item.update({'kind':'symlink' if member.issym() else 'hardlink','link_deferred':True,'original_target':member.linkname})
            elif member.isreg():
                item.update({'kind':'regular','SHA256':write_regular(root,name,archive.extractfile(member),member.size,budget,'native'),'notice':is_notice(name)})
            else:raise ValueError('Device/FIFO/unsupported native member')
            records.append(item)
    # Tar ends before its padding; drain the bounded stream so the trusted
    # decompressor cannot block forever on an unread stdout pipe.
    while reader.read(65536):budget.check()
    return records


def unpack_wheel(archive_path,root,expected_expanded,budget,expected_entries=None):
    with zipfile.ZipFile(archive_path) as archive:
        entries=archive.infolist();seen=set()
        if len(entries)>20000 or sum(x.file_size for x in entries)!=expected_expanded or (expected_entries is not None and len(entries)!=expected_entries):
            raise ValueError('Exact registered wheel expansion changed')
        for entry in entries:
            name=safe_path(entry.filename,allow_root=entry.is_dir());kind=stat.S_IFMT(entry.external_attr>>16)
            if name in seen or entry.flag_bits&1 or entry.compress_type not in [0,8] or kind not in [0,stat.S_IFREG,stat.S_IFDIR]:
                raise ValueError('Unsafe/duplicate/special wheel member')
            seen.add(name)
        root.mkdir(parents=True,exist_ok=False,mode=0o700);records=[]
        for entry in entries:
            budget.check();name=safe_path(entry.filename,allow_root=entry.is_dir())
            if entry.is_dir():destination(root,name,directory=True).mkdir(parents=True,exist_ok=True,mode=0o700)
            else:
                with archive.open(entry) as source:checksum=write_regular(root,name,source,entry.file_size,budget,'wheel')
                records.append({'path':name,'bytes':entry.file_size,'kind':'regular','SHA256':checksum,
                    'notice':is_notice(name),'startup_pth_not_executed':name.endswith('.pth'),
                    'entrypoint_metadata':name.endswith('.dist-info/entry_points.txt')})
    return records


def validate_artifacts(artifacts,native,python):
    """Bind the execution recipe back to the unchanged publisher manifests."""
    wheels={row['name']:row for row in python['packages'] if row['source']!='existing_read_only_distribution'}
    expected={('deb',name) for name in native['private_packages']}|{('wheel',name) for name in wheels}
    seen=set()
    for artifact in artifacts:
        key=(artifact['kind'],artifact['name'])
        if key not in expected or key in seen:raise ValueError('Unknown/duplicate publisher artifact')
        seen.add(key)
        if artifact['kind']=='deb':
            row=native['private_packages'][artifact['name']]
            if (artifact['version']!=row['Version'] or artifact['bytes']!=int(row['Size']) or artifact['SHA256']!=row['SHA256']
                    or urlparse(artifact['url']).path!='/ubuntu/'+row['Filename']):raise ValueError('Native publisher descriptor changed')
        else:
            row=wheels[artifact['name']]
            pairs=[('version','version'),('url','url'),('bytes','new_archive_bytes'),('SHA256','publisher_SHA256'),
                   ('expanded_bytes','new_expanded_bytes'),('expected_ZIP_entries','ZIP_entry_count')]
            if any(artifact[a]!=row[b] for a,b in pairs):raise ValueError('Wheel publisher descriptor/expansion changed')
    if seen!=expected:raise ValueError('Publisher closure was silently excluded')


@contextlib.contextmanager
def bounded_stream(command,stderr_path,budget,wall_seconds=30):
    """Watch only our child group; stdout is a bounded tar reader, not a log."""
    budget.reserve(65536);stopped=threading.Event();problems=[];started=time.monotonic();child=None
    def limits():
        resource.setrlimit(resource.RLIMIT_AS,(256*MIB,256*MIB))
        resource.setrlimit(resource.RLIMIT_CPU,(15,15))
        resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
    def kill():
        # The session leader can exit while a descendant still holds stdout.
        # Its owned process group must be terminated even after leader exit.
        if child is not None:
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    def watch():
        while not stopped.wait(.05):
            try:
                budget.check()
                if time.monotonic()-started>wall_seconds:raise TimeoutError('Trusted decompressor wall cap')
            except Exception as error:problems.append(error);kill();return
    with Path(stderr_path).open('xb') as stderr:
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=stderr,
            env={'PATH':'/usr/bin:/bin','LC_ALL':'C'},preexec_fn=limits,start_new_session=True)
        monitor=threading.Thread(target=watch,daemon=True);monitor.start()
        try:
            yield child.stdout
            code=child.wait(timeout=max(.1,wall_seconds-(time.monotonic()-started)))
            if code:raise RuntimeError('Trusted decompressor nonzero exit '+str(code))
        finally:
            stopped.set();kill();child.wait();child.stdout.close();monitor.join(timeout=1)
            if problems:raise problems[0]


def authenticate(plan):
    for name,expected in plan['input_SHA256'].items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT) or digest(path)!=expected:raise ValueError('Registered input changed: '+name)
    validate_artifacts(plan['artifacts'],read(ROOT/NATIVE_RECEIPT),read(ROOT/PYTHON_RECEIPT))
    if plan['source_private_prefix']!=read(ROOT/SOURCE_RECEIPT)['private_prefix'] or plan['Python_metadata_private_prefix']!=read(ROOT/PYTHON_RECEIPT)['private_metadata_prefix']:
        raise ValueError('Prepared source/metadata prefix changed')
    source=Path(plan['source_private_prefix'])
    for row in plan['source_files']:
        path=source/row['path']
        if not path.resolve().is_relative_to(source) or digest(path)!=row['SHA256'] or path.stat().st_size!=row['bytes']:
            raise ValueError('Pinned LM source changed')
    for borrowed in plan['borrowed']:
        site=Path(borrowed['site_root'])
        allowed=[ROOT/'.venv/lib/python3.11/site-packages',ROOT/'artifacts/tools/hdf5_reader_v1/site-packages']
        if site not in allowed:raise ValueError('Unapproved read-only borrowed prefix')
        directory=Path(borrowed['metadata_path'])
        if directory.parent!=site or digest(directory/'METADATA')!=borrowed['METADATA_SHA256']:
            raise ValueError('Borrowed package metadata changed')
        if borrowed['RECORD_SHA256'] and digest(directory/'RECORD')!=borrowed['RECORD_SHA256']:
            raise ValueError('Borrowed package RECORD changed')
        module={'numpy':'numpy','pandas':'pandas','scipy':'scipy','h5py':'h5py','packaging':'packaging',
                'python-dateutil':'dateutil','pytz':'pytz','tzdata':'tzdata'}.get(borrowed['name'])
        if module is None:raise ValueError('Unregistered borrowed package name')
        allowed_names={module,module+'.libs',directory.name}
        for path in borrowed['allowed_paths']:
            if Path(path).parent!=site or Path(path).name not in allowed_names or not Path(path).exists() or not Path(path).resolve().is_relative_to(ROOT):
                raise ValueError('Borrowed package allowlist changed/escaped')
    tool=Path(plan['trusted_decompressor']['path'])
    if str(tool)!='/usr/bin/dpkg-deb':raise ValueError('Only the host dpkg-deb data decompressor is permitted')
    if tool.resolve().stat().st_uid!=0 or digest(tool)!=plan['trusted_decompressor']['SHA256']:
        raise ValueError('Trusted host dpkg-deb changed')


def write_inventory(path,records,budget):
    body=json.dumps(records,sort_keys=True,separators=(',',':')).encode();budget.reserve(len(body),'metadata')
    with Path(path).open('xb') as handle:handle.write(body)
    return {'bytes':len(body),'SHA256':hashlib.sha256(body).hexdigest()}


def prepare(output):
    if output.exists():raise ValueError('Fresh draft protocol required')
    native=read(ROOT/NATIVE_RECEIPT);python=read(ROOT/PYTHON_RECEIPT);source=read(ROOT/SOURCE_RECEIPT)
    if not python['complete'] or not source['complete'] or native['unresolved']:raise ValueError('Complete declared closures required')
    artifacts=[]
    for name,package in sorted(native['private_packages'].items()):
        base='https://security.ubuntu.com/ubuntu/' if package['publisher_pocket'].endswith('security') else 'https://archive.ubuntu.com/ubuntu/'
        artifacts.append({'id':'native_'+name,'name':name,'version':package['Version'],'kind':'deb',
            'url':base+package['Filename'],'bytes':int(package['Size']),'SHA256':package['SHA256']})
    borrowed=[]
    module_names={'numpy':'numpy','pandas':'pandas','scipy':'scipy','h5py':'h5py','packaging':'packaging',
                  'python-dateutil':'dateutil','pytz':'pytz','tzdata':'tzdata'}
    for package in python['packages']:
        if package['source']=='existing_read_only_distribution':
            site=Path(package['site_root']);module=module_names[package['name']]
            paths=[site/module,Path(package['metadata_path'])]
            if (site/(module+'.libs')).exists():paths.append(site/(module+'.libs'))
            borrowed.append({key:package[key] for key in ['name','version','site_root','metadata_path','METADATA_SHA256','RECORD_SHA256']})
            borrowed[-1]['allowed_paths']=[str(path) for path in paths]
        else:artifacts.append({'id':'wheel_'+package['name'],'name':package['name'],'version':package['version'],'kind':'wheel',
            'url':package['url'],'bytes':package['new_archive_bytes'],'SHA256':package['publisher_SHA256'],
            'expanded_bytes':package['new_expanded_bytes'],'expected_ZIP_entries':package['ZIP_entry_count']})
    if len(artifacts)!=35 or sum(x['bytes'] for x in artifacts)!=38367907:raise ValueError('Registered payload closure changed')
    paths=[NATIVE_RECEIPT,PYTHON_RECEIPT,NOTICE_RECEIPT,SOURCE_RECEIPT,
        'results/isosplicer_lm_selected_source_manifest_v1.json','results/isosplicer_lm_selected_source_manifest_amendment_v2.json',
        'results/isosplicer_lm_cmake_source_audit_v1.json','results/resource_budget_phase_v4.json',
        'scripts/stage_lm_payloads.py','tests/test_lm_payload_stage.py',
        'artifacts/tools/hdf5_reader_v1/installation_receipt.json','artifacts/tools/hdf5_reader_v1/reader_validation.json']
    plan={'schema':'vhcell.lm_data_only_payload_stage.v1','status':'DRAFT_ROOT_REVIEW_REQUIRED',
        'revision':2,'supersedes_unexecuted_draft':'models/isosplicer_lm_payload_stage_draft_v1.json',
        'revision_reason':'Tested owned-group cleanup after leader exit; no publisher/budget/staging/model changes. Compact JSON formatting only.',
        'action':'acquire_unpack_inventory_only','candidate_commit':source['candidate_commit'],
        'input_SHA256':{name:digest(ROOT/name) for name in paths},'artifacts':artifacts,'borrowed':borrowed,
        'source_private_prefix':source['private_prefix'],'source_files':read(Path(source['private_prefix'])/'source_validation.json'),
        'Python_metadata_private_prefix':python['private_metadata_prefix'],'trusted_decompressor':{'path':'/usr/bin/dpkg-deb','SHA256':digest('/usr/bin/dpkg-deb')},
        'phase_private_file_cap_bytes':224*MIB,'future_build_reserved_bytes':160*MIB,'combined_candidate_cap_bytes':384*MIB,
        'native_archive_and_regular_expansion_cap_bytes':96*MIB,
        'wheel_archive_and_exact_expansion_cap_bytes':python['new_wheel_compressed_bytes']+python['new_wheel_declared_expanded_bytes'],
        'private_inventory_cap_bytes':4*MIB,'maximum_payload_HTTP_body_bytes':48*MIB,'expected_payload_body_bytes':38367907,
        'minimum_MemAvailable_bytes':6*GIB,'minimum_root_tmpfs_free_bytes':GIB,'maximum_project_path_visible_bytes':GIB,
        'other_durable_reserve_bytes':3*MIB,'maximum_current_durable_receipt_bytes':128*1024,
        'wall_seconds':300,'CPU_count':1,'main_process_address_space_bytes':256*MIB,'initial_process_reserve_bytes':512*MIB,
        'native_links_materialized':False,'package_executable_permissions_enabled':False,
        'venv_creation_install_build_or_package_import':False,'automatic_retries':0,
        'durable_receipt':'results/isosplicer_lm_payload_stage_v1.json'}
    authenticate(plan)
    with output.open('x') as handle:json.dump(plan,handle,separators=(',',':'))
    print(json.dumps({'draft':str(output),'SHA256':digest(output),'artifacts':len(artifacts),'payload_bytes':38367907}))


def run(protocol,expected):
    plan=read(protocol);require_frozen(plan,digest(protocol),expected);authenticate(plan)
    if (plan['phase_private_file_cap_bytes']!=224*MIB or plan['future_build_reserved_bytes']!=160*MIB
            or plan['native_archive_and_regular_expansion_cap_bytes']!=96*MIB
            or plan['maximum_current_durable_receipt_bytes']>128*1024 or plan['wall_seconds']>300
            or plan['venv_creation_install_build_or_package_import'] or plan['native_links_materialized']):
        raise ValueError('Unsupported reviewed data-only bounds/actions')
    output=(ROOT/plan['durable_receipt']).resolve()
    if not output.is_relative_to(ROOT):raise ValueError('Durable receipt must stay in project')
    if output.exists():raise ValueError('Fresh stage receipt required; no duplicate payload acquisition')
    user_root=Path('/run/user')/str(os.getuid())
    if user_root.stat().st_uid!=os.getuid() or user_root.stat().st_mode&0o077:raise ValueError('Private user RAM directory required')
    mounts=[line.split() for line in Path('/proc/self/mountinfo').read_text().splitlines()]
    matches=[row for row in mounts if row[4]==str(user_root)]
    if len(matches)!=1 or matches[0][matches[0].index('-')+1]!='tmpfs':raise ValueError('Private prefix must be on the expected user tmpfs')
    initial_mem=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    if initial_mem<plan['minimum_MemAvailable_bytes']+plan['initial_process_reserve_bytes']+plan['phase_private_file_cap_bytes']:
        raise RuntimeError('Initial memory reserve insufficient for data-only phase')
    if min(shutil.disk_usage(ROOT).free-plan['maximum_current_durable_receipt_bytes'],shutil.disk_usage(user_root).free-plan['phase_private_file_cap_bytes'])<GIB:
        raise RuntimeError('Initial root/tmpfs free reserve failed')
    private=Path(tempfile.mkdtemp(prefix='vhcell-lm-payloads-',dir=user_root));private.chmod(0o700)
    started=time.monotonic();last_project_check=[0.];artifact_results=[];failure=None
    fixed=sum(p.stat().st_size for prefix in [Path(plan['source_private_prefix']),Path(plan['Python_metadata_private_prefix'])] for p in prefix.rglob('*') if p.is_file())
    def live():
        if time.monotonic()-started>plan['wall_seconds']:raise TimeoutError('Payload stage wall cap')
        mem=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if mem<plan['minimum_MemAvailable_bytes'] or shutil.disk_usage(ROOT).free-plan['maximum_current_durable_receipt_bytes']<GIB or shutil.disk_usage(private).free<GIB:
            raise RuntimeError('Memory/root/tmpfs free floor failed')
        if time.monotonic()-last_project_check[0]>1:
            project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
            if project+plan['other_durable_reserve_bytes']+plan['maximum_current_durable_receipt_bytes']>=GIB:
                raise RuntimeError('Project cap with remaining durable reserves failed')
            last_project_check[0]=time.monotonic()
    def reserve_free(count):
        mem=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if mem-count<plan['minimum_MemAvailable_bytes'] or shutil.disk_usage(private).free-count<GIB:
            raise RuntimeError('New file would cross RAM/tmpfs free floor')
    budget=ReserveBudget(plan['phase_private_file_cap_bytes'],{'native':96*MIB,
        'wheel':plan['wheel_archive_and_exact_expansion_cap_bytes'],'metadata':plan['private_inventory_cap_bytes']},fixed,live,plan['maximum_payload_HTTP_body_bytes'],reserve_free)
    resource.setrlimit(resource.RLIMIT_AS,(plan['main_process_address_space_bytes'],plan['main_process_address_space_bytes']))
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    def interrupted(signum,frame):raise RuntimeError('Supervisor requested termination '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    for directory in ['archives','native','wheels','inventories','logs']:(private/directory).mkdir(mode=0o700)
    print(json.dumps({'private_prefix':str(private),'action':plan['action']}),flush=True)
    try:
        live()
        for artifact in plan['artifacts']:
            if digest(protocol)!=expected:raise ValueError('Frozen protocol changed')
            authenticate(plan);identifier=artifact['id']
            if not identifier or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-' for x in identifier):raise ValueError('Unsafe frozen artifact identifier')
            archive=private/'archives'/(identifier+'.'+artifact['kind'])
            record={'id':identifier,'publisher_url':artifact['url'],'private_archive_path':str(archive)}
            artifact_results.append(record)
            record['download']=download_payload(artifact,archive,budget)
            if digest(archive)!=artifact['SHA256'] or archive.stat().st_size!=artifact['bytes']:raise ValueError('Authenticated payload changed before unpacking')
            if artifact['kind']=='wheel':
                rows=unpack_wheel(archive,private/'wheels'/identifier,artifact['expanded_bytes'],budget,artifact['expected_ZIP_entries'])
            elif artifact['kind']=='deb':
                tool=plan['trusted_decompressor']['path']
                with bounded_stream([tool,'--fsys-tarfile',str(archive)],private/'logs'/(identifier+'.stderr'),budget) as stream:
                    rows=unpack_native_tar(stream,private/'native',budget)
            else:raise ValueError('Unknown registered artifact kind')
            inventory=private/'inventories'/(identifier+'.json');record['inventory']=write_inventory(inventory,rows,budget)
            record.update({'entries':len(rows),'regular_bytes':sum(row['bytes'] for row in rows if row['kind']=='regular'),
                'deferred_links':sum(row.get('link_deferred',False) for row in rows),'notices':sum(row.get('notice',False) for row in rows),
                'source_private_inventory':str(inventory),'package_code_executed':False})
            authenticate(plan)
            if digest(protocol)!=expected:raise ValueError('Frozen protocol changed after artifact')
            print(json.dumps({'staged_artifacts':len(artifact_results),'id':identifier}),flush=True)
        if budget.network_bytes!=plan['expected_payload_body_bytes']:raise ValueError('Exact aggregate payload-body count differs')
        live()
    except Exception as error:failure={'type':type(error).__name__,'message':str(error)}
    finally:
        try:
            authenticate(plan)
            if digest(protocol)!=expected:raise ValueError('Frozen protocol changed at exit')
        except Exception as error:
            if failure is None:failure={'type':'IntegrityError','message':str(error)}
            else:failure['exit_integrity_error']=str(error)
        actual=sum(p.stat().st_size for p in private.rglob('*') if p.is_file())
        if fixed+actual>plan['phase_private_file_cap_bytes']:failure={'type':'BudgetError','message':'Actual phase private bytes exceeded cap'}
        result={'schema':'vhcell.lm_data_only_payload_stage.v1','passed':failure is None,'failure':failure,
            'protocol_SHA256':expected,'private_prefix':str(private),'private_stage_actual_file_bytes':actual,
            'fixed_source_metadata_actual_bytes':fixed,'reservation_upper_bound_bytes':budget.total,
            'HTTP_payload_body_bytes':budget.network_bytes,'body_counter_excludes_HTTP_TLS_headers':True,
            'artifacts':artifact_results,'input_SHA256':plan['input_SHA256'],'wall_seconds':time.monotonic()-started,
            'no_native_links_or_borrowed_aliases_materialized':True,'no_package_binary_import_build_install_or_venv_creation':True,
            'not_a_runnable_environment':True,'future_path_license_and_build_review_required':True}
        body=json.dumps(result,indent=2)+'\n'
        if len(body.encode())>plan['maximum_current_durable_receipt_bytes']:raise RuntimeError('Current durable result cap')
        with output.open('x') as handle:handle.write(body)
        print(json.dumps({'passed':failure is None,'receipt':str(output),'SHA256':digest(output)}),flush=True)
    if failure:raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    draft=commands.add_parser('prepare');draft.add_argument('--output',type=Path,required=True)
    execute=commands.add_parser('run');execute.add_argument('--protocol',type=Path,required=True);execute.add_argument('--protocol-sha',required=True)
    args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT:raise ValueError('Exact remote project root required')
    if args.command=='prepare':prepare(args.output)
    else:run(args.protocol,args.protocol_sha)


if __name__=='__main__':main()
