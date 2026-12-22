#!/usr/bin/env python3
"""Authenticate and extract two small Debian packages into an isolated tool."""

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import shutil
import subprocess
import tarfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT/'artifacts/tools/qsopt_ex_v1'
RESERVE = 15*1024**2
MAX_TOOL = 3*1024**2
ARCHIVES = [
    ('qsopt-ex_2.5.10.3-3_amd64.deb',10056,
     '6665c48c82c881fb466c6dafc3b4580ed525cc23dccd86c2ffd922453c799d19'),
    ('libqsopt-ex2t64_2.5.10.3-3_amd64.deb',525752,
     '1bd154697abc3048d65b35c5885b1352a42394a49cafc5313add2227f4203442'),
]


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def project_bytes():
    # Match the project's existing guard, including symlink target aliases.
    return sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())


def require_space(additional):
    if (project_bytes()+additional+RESERVE >= 1024**3
            or shutil.disk_usage(ROOT).free-additional <= 1024**3):
        raise RuntimeError('Project/reservation/root-free budget exceeded')


def main():
    if Path.cwd().resolve() != ROOT:
        raise ValueError('Run from the exact project root')
    require_space(sum(a[1] for a in ARCHIVES))
    DESTINATION.mkdir(parents=True, exist_ok=False)
    try:
        manifest, members, contents = [], [], {}
        for name, size, checksum in ARCHIVES:
            url = 'https://deb.debian.org/debian/pool/main/q/qsopt-ex/'+name
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = response.read(size+1)
            if len(payload) != size or sha256(payload) != checksum:
                raise ValueError('Publisher size/SHA mismatch: '+name)
            archive = DESTINATION/name
            archive.write_bytes(payload)
            metadata = subprocess.run(['dpkg-deb','--fsys-tarfile',str(archive)],
                check=True, capture_output=True, timeout=10).stdout
            with tarfile.open(fileobj=io.BytesIO(metadata), mode='r:') as package:
                for member in package.getmembers():
                    path = posixpath.normpath(member.name)
                    if PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts:
                        raise ValueError('Unsafe package member')
                    if not (member.isdir() or member.isfile() or member.issym()):
                        raise ValueError('Unsupported package member type')
                    if member.issym():
                        target = posixpath.normpath(posixpath.join(posixpath.dirname(path),member.linkname))
                        if PurePosixPath(member.linkname).is_absolute() or '..' in PurePosixPath(target).parts:
                            raise ValueError('Unsafe package symlink')
                    members.append({'path':path,'bytes':member.size,'symlink':member.linkname if member.issym() else None})
                    if member.isfile():
                        contents[path] = package.extractfile(member).read()
            manifest.append({'name':name,'url':url,'bytes':size,'publisher_SHA256':checksum,
                             'actual_SHA256':sha256(payload)})
        notices = {p:b for p,b in contents.items() if p.endswith('/copyright')}
        if len(notices) != 2 or any(b'License: GPL-2+ or Research-Use-Only or GPL-3+' not in b for b in notices.values()):
            raise ValueError('Expected package reuse-license choices missing')
        licenses = {name:(Path('/usr/share/common-licenses')/name).read_bytes()
                    for name in ['GPL-2','GPL-3','LGPL-2.1']}
        regular = sum(len(b) for b in contents.values())
        # A symlink retains only its link text, but the pre-existing project
        # guard also counts the target bytes. Budget both interpretations.
        alias_bytes = 0
        for member in members:
            if member['symlink']:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(member['path']),member['symlink']))
                alias_bytes += len(contents[target])
        physical_projection = sum(a[1] for a in ARCHIVES)+regular+sum(map(len,licenses.values()))+16384
        if physical_projection > MAX_TOOL:
            raise RuntimeError('Compressed/expanded tool exceeds3MiB')
        require_space(regular+alias_bytes+sum(map(len,licenses.values()))+16384)
        for name,_,_ in ARCHIVES:
            subprocess.run(['dpkg-deb','--extract',str(DESTINATION/name),str(DESTINATION)],check=True,timeout=10)
        (DESTINATION/'LICENSES').mkdir()
        for name,payload in licenses.items():
            (DESTINATION/'LICENSES'/name).write_bytes(payload)
        library = DESTINATION/'usr/lib/x86_64-linux-gnu'
        environment = dict(os.environ, LD_LIBRARY_PATH=str(library))
        linked = subprocess.run(['ldd',str(DESTINATION/'usr/bin/esolver')],
            env=environment,capture_output=True,text=True,timeout=5)
        if linked.returncode or 'not found' in linked.stdout+linked.stderr:
            raise RuntimeError('Isolated binary dependency check failed')
        (DESTINATION/'requirements.txt').write_text(
            '# Isolated Debian tool; not a pip requirement or system install.\n'+
            '\n'.join(a['url']+' --hash=sha256:'+a['actual_SHA256'] for a in manifest)+'\n')
        receipt = {'tool':'QSopt_ex','Debian_version':'2.5.10.3-3','architecture':'amd64',
            'acquisition_script_SHA256':sha256(Path(__file__).read_bytes()),'archives':manifest,
            'package_members':members,'expanded_regular_file_bytes':regular,'project_alias_target_bytes':alias_bytes,
            'reuse_route':'GPL-3+ option for package/fork, with per-file LGPL-2.1+ notices retained; no Research-Use-Only assumption',
            'copyright_SHA256':{p:sha256(b) for p,b in notices.items()},
            'common_license_texts_SHA256':{p:sha256(b) for p,b in licenses.items()},
            'library_environment_scope':'LD_LIBRARY_PATH only in child processes',
            'ldd':linked.stdout,'system_or_main_venv_modified':False,
            'native_LP_solved_during_acquisition':False,
            'compressed_plus_expanded_projection_bytes':physical_projection,
            'reserved_other_outputs_bytes':RESERVE,
            'file_SHA256':{str(p.relative_to(DESTINATION)):sha256(p.read_bytes()) for p in DESTINATION.rglob('*') if p.is_file()},
            'project_bytes_before_receipt':project_bytes(),'root_free_bytes':shutil.disk_usage(ROOT).free}
        require_space(16384)
        (DESTINATION/'installation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({'passed':True,'tool':str(DESTINATION),'project_bytes':project_bytes(),
                          'expanded_regular_file_bytes':regular,'project_alias_target_bytes':alias_bytes,
                          'receipt_SHA256':sha256((DESTINATION/'installation_receipt.json').read_bytes())}))
    except Exception as error:
        (DESTINATION/'acquisition_failure.json').write_text(json.dumps({'error':str(error)})+'\n')
        raise


if __name__ == '__main__':
    main()
