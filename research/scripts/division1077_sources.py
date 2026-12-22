"""Audit CC0 ALFI annotations without retrieving an 8.4 GB image corpus."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import requests

CATALOG = 'https://api.figshare.com/v2/articles/23798451'
CTMC = 'https://motchallenge.net/data/CTMC-v1/'
ALFI = 'https://ndownloader.figshare.com/files/41740227'
SIZE = 8423073056
MD5 = 'fe3326323c10b1748302e962eae26150'


def require_content(start,end,size,status,content):
    if status!=206 or content!=f'bytes {start}-{end}/{size}':
        raise ValueError(f'Bad range response {status} {content}')


class Parts(io.RawIOBase):
    def __init__(self):
        self.pos = self.count = 0
        self.cache = {}
        self.session = requests.Session()

    def tell(self):
        return self.pos

    def seek(self,offset,whence=0):
        self.pos = (0,self.pos,SIZE)[whence]+offset
        if self.pos<0:
            raise OSError('negative position')
        return self.pos

    def read(self,size=-1):
        stop = min(SIZE,self.pos+size) if size>=0 else SIZE
        if stop-self.pos>16*2**20:
            raise ValueError('unexpectedly large read')
        block = 256*1024
        pieces = []
        while self.pos<stop:
            left = (self.pos//block)*block
            right = min(left+block,SIZE)-1
            if left not in self.cache:
                with self.session.get(ALFI,stream=True,timeout=25,
                                      headers={'Range':f'bytes={left}-{right}'}) as r:
                    require_content(left,right,SIZE,r.status_code,r.headers.get('Content-Range'))
                    buf = r.content
                assert len(buf)==right-left+1
                self.cache[left] = buf
                self.count += len(buf)
            nxt = min(right+1,stop)
            pieces.append(self.cache[left][self.pos-left:nxt-left])
            self.pos = nxt
        return b''.join(pieces)


def choose(z):
    members = []
    for i in range(1,9):
        key = f'MI{i:02}_DTLTruth.csv'
        hits = [m for m in z.infolist() if Path(m.filename).name==key and '__MACOSX' not in m.filename]
        if len(hits)!=1:
            raise ValueError(f'{key} found {len(hits)} times')
        members.append(hits[0])
    return members


def save(path,content):
    with path.open('xb') as f:
        f.write(content)
    return hashlib.sha256(content).hexdigest()


def acquire(root):
    assert __debug__
    root.mkdir()
    r = requests.get(CATALOG,timeout=20)
    r.raise_for_status()
    meta = r.json()
    assert meta['version']==1 and meta['license']['name']=='CC0'
    info, = meta['files']
    assert (info['id'],info['size'],info['computed_md5'])==(41740227,SIZE,MD5)
    receipt = dict(article=CATALOG,doi=meta['doi'],license=meta['license'],url=ALFI,
                   archive_size=SIZE,publisher_md5=MD5,verified_whole_archive=False,
                   article_sha256=save(root/'article.json',r.content),members={})
    ctmc = requests.get(CTMC,timeout=20)
    ctmc.raise_for_status()
    assert 'CC BY-NC-SA 3.0' in ctmc.text
    receipt['ctmc_metadata'] = dict(url=CTMC,license='CC BY-NC-SA 3.0',
                                     sha256=save(root/'ctmc.html',ctmc.content))
    resource = Parts()
    with ZipFile(resource) as z:
        print(len(z.namelist()),[k for k in z.namelist() if k.endswith('DTLTruth.csv')][:12],flush=True)
        for m in choose(z):
            key = Path(m.filename).name
            buf = z.read(m)  # ZipFile verifies each member CRC.
            receipt['members'][key] = dict(path=m.filename,crc32=f'{m.CRC:08x}',
                                           bytes=len(buf),sha256=save(root/key,buf))
            print(key,len(buf),flush=True)
    receipt['range_bytes'] = resource.count
    print(save(root/'receipt.json',(json.dumps(receipt,indent=2)+'\n').encode()))


if __name__=='__main__':
    acquire(Path(sys.argv[1]))
