#!/usr/bin/env python3
"""One separately authorized direct import, with observed loader identity.

This helper is imported by pure parser tests without importing LM/NumPy.
Only main() imports the tested binding; it never creates a biological model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys


def mapped_files(text):
    rows={}
    for line in text.splitlines():
        fields=line.split(None,5)
        if len(fields)<6 or not fields[5].startswith('/'):continue
        path=fields[5]
        if path.endswith(' (deleted)'):raise ValueError('Cannot authenticate deleted mapped file')
        try:inode=int(fields[4]);device=[int(x,16) for x in fields[3].split(':')]
        except ValueError as error:raise ValueError('Malformed file identity in maps') from error
        if inode<=0 or len(device)!=2:raise ValueError('Invalid mapped file identity')
        identity={'path':path,'device_major':device[0],'device_minor':device[1],'inode':inode}
        if path in rows and rows[path]!=identity:raise ValueError('Conflicting mapped identities for one path')
        rows[path]=identity
        if len(rows)>512:raise ValueError('Mapped file-count cap')
    return [rows[key] for key in sorted(rows)]


def loaded_files():
    rows=mapped_files(Path('/proc/self/maps').read_text())
    for row in rows:
        path=Path(row['path']);before=path.stat()
        if (before.st_ino!=row['inode'] or os.major(before.st_dev)!=row['device_major'] or os.minor(before.st_dev)!=row['device_minor'] or not path.is_file()):
            raise ValueError('Mapped path does not identify observed inode')
        checksum=hashlib.sha256()
        with path.open('rb') as handle:
            for body in iter(lambda:handle.read(1024**2),b''):checksum.update(body)
        after=path.stat()
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('Mapped file changed during inspection')
        row.update(bytes=after.st_size,SHA256=checksum.hexdigest())
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['output','prefix','proxy','extension']:parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Fresh direct import output required')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    before=loaded_files();failure=None;modules={}
    try:
        import numpy
        import lm
        import _pythonlm
        if numpy.__version__!='2.4.6':raise ValueError('Unexpected NumPy version')
        if Path(sys.prefix).resolve()!=args.prefix.resolve():raise ValueError('Unexpected private Python prefix')
        if Path(lm.__file__).resolve()!=args.proxy.resolve() or Path(_pythonlm.__file__).resolve()!=args.extension.resolve():raise ValueError('Imported binding path mismatch')
        if not hasattr(lm,'GillespieDSolver') or not hasattr(lm,'SimulationFile'):raise ValueError('Expected direct native classes absent')
        if 'h5py' in sys.modules or 'pyLM' in sys.modules:raise ValueError('Out-of-scope package imported')
        modules={'lm_path':lm.__file__,'extension_path':_pythonlm.__file__,'numpy_version':numpy.__version__,'Python_prefix':sys.prefix}
    except Exception as error:failure={'type':type(error).__name__,'message':str(error)}
    after=loaded_files();old={row['path'] for row in before}
    result={'schema':'vhcell.lm_direct_import_identity.v1','passed':failure is None,'failure':failure,
        'modules':modules,'loaded_files_before':before,'loaded_files_after':after,
        'new_loaded_paths':[row['path'] for row in after if row['path'] not in old],
        'h5py_imported':'h5py' in sys.modules,'pyLM_imported':'pyLM' in sys.modules,
        'scope':'One direct binding import and observed mapped-file identity; no SSA, pyLM, h5py, model initialization, or historical environment equality.'}
    body=json.dumps(result,indent=2)+'\n'
    if len(body.encode())>128*1024:raise ValueError('Direct import identity output cap')
    with args.output.open('x') as handle:handle.write(body)
    print(json.dumps({'passed':failure is None,'loaded_file_count':len(after)}))
    if failure:raise SystemExit(1)


if __name__=='__main__':main()
