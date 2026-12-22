"""Small, bounded, data-only raw preservation; original owned files stay intact."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import tarfile


def archive_raw_files(private,files,output,max_bytes):
    private=Path(private).resolve();output=Path(output)
    if output.parent.resolve()!=private or type(max_bytes) is not int or not 0<max_bytes<=1024**2:
        raise ValueError('Bounded archive inside the owned prefix required')
    payloads={};total=0
    for candidate in files:
        path=Path(candidate)
        if (path.parent.resolve()!=private or path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode)
                or re.fullmatch(r'[A-Za-z0-9_.-]+',path.name) is None or path.name=='manifest.json'
                or path.name in payloads or path==output):
            raise ValueError('Distinct literal immediate owned regular files required')
        before=path.stat()
        if total+before.st_size>4*1024**2:raise ValueError('Raw source byte cap')
        with path.open('rb') as handle:body=handle.read(4*1024**2+1)
        after=path.stat()
        if (len(body)!=before.st_size or (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)
                !=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)):
            raise ValueError('Owned raw file changed during preservation')
        total+=len(body);payloads[path.name]=body
    if not payloads:raise ValueError('Nonempty raw evidence required')
    ledger={name:{'bytes':len(body),'SHA256':hashlib.sha256(body).hexdigest()} for name,body in sorted(payloads.items())}
    manifest=(json.dumps(ledger,indent=2)+'\n').encode()

    class BoundedWriter:
        def __init__(self,handle):self.handle=handle;self.total=0
        def write(self,body):
            if self.total+len(body)>max_bytes:raise ValueError('Compressed preservation byte cap')
            written=self.handle.write(body);self.total+=written;return written
        def flush(self):self.handle.flush()

    with output.open('xb') as sink:
        bounded=BoundedWriter(sink)
        with gzip.GzipFile(filename='',mode='wb',fileobj=bounded,mtime=0) as compressed:
            with tarfile.open(fileobj=compressed,mode='w|',format=tarfile.USTAR_FORMAT) as archive:
                for name,body in list(sorted(payloads.items()))+[('manifest.json',manifest)]:
                    header=tarfile.TarInfo(name);header.size=len(body);header.mode=0o600;header.mtime=0
                    archive.addfile(header,io.BytesIO(body))
    return {'members':len(payloads),'raw_bytes':total,'bytes':output.stat().st_size,
            'SHA256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'manifest_SHA256':hashlib.sha256(manifest).hexdigest(),'member_SHA256':ledger,
            'private_originals_unchanged':True}
