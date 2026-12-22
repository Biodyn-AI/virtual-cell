"""Recover complete protein group and run metadata from the indexed public PRIDE MaxQuant ZIP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zipfile
import zlib

from score_flat90_transfer import require
from vhcell.archive_window import ArchiveWindow

URL='https://ftp.ebi.ac.uk/pride/data/archive/2022/11/PXD031071/Proteome_txt.zip'
SIZE=2505031378
ETAG='"954fbed2-5ed6d96c0f700"'
NAMES=('proteinGroups_XX.txt','parameters.txt','summary.txt')


def fetch(first,last):
    headers={'Range':f'bytes={first}-{last}','If-Match':ETAG}
    with urlopen(Request(URL,headers=headers),timeout=50) as reply:
        require(reply.status==206 and reply.headers['Content-Range']==f'bytes {first}-{last}/{SIZE}' and
                reply.headers['ETag']==ETAG,'Changed PRIDE archive or unidentified partial response')
        raw=reply.read()
    require(len(raw)==last-first+1,'Incomplete archive read')
    return raw


def recover(directory):
    directory.mkdir(parents=True,exist_ok=True)
    start=SIZE-65536
    central=fetch(start,SIZE-1)
    with zipfile.ZipFile(ArchiveWindow(central,offset=start,total_size=SIZE)) as archive:
        receipt={}
        for name in NAMES:
            item=archive.getinfo('Proteome_txt/'+name)
            offset=item.header_offset
            header=fetch(offset,offset+29)
            sig,ver,flag,method,tm,dt,crc,packed,expanded,n,e=struct.unpack('<4s5H3I2H',header)
            require(sig==b'PK\x03\x04' and method==zipfile.ZIP_DEFLATED and not flag&1,
                    'Unexpected local ZIP member')
            body=fetch(offset+30,offset+29+n+e+item.compress_size)
            require(body[:n].decode()==item.filename,'Member filename changed')
            raw=zlib.decompress(body[n+e:],-15)
            require(len(raw)==item.file_size and zlib.crc32(raw)==item.CRC,'Physical ZIP member failed CRC or size')
            out=directory/name
            if out.exists():require(out.read_bytes()==raw,'Different existing recovered member')
            else:out.write_bytes(raw)
            receipt[name]=dict(crc32=f'{item.CRC:08x}',bytes=len(raw),sha256=sha256(raw).hexdigest(),
                               archive_range=[offset,offset+29+n+e+item.compress_size])
    return dict(url=URL,etag=ETAG,archive_bytes=SIZE,central_sha256=sha256(central).hexdigest(),members=receipt)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    receipt=recover(args.directory)
    (args.directory/'PRIDE-recovered.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt['members']))
