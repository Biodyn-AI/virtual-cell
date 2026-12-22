"""Restore the original archived WEKE implementation and its four verified author tables."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile


ZENODO = 'https://zenodo.org/api/records/21286516/files/hongtucui/DrGee-v1.0.zip/content'
REPO = Path(__file__).resolve().parents[1]


def checksum(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1 << 20),b''):
            h.update(chunk)
    return h.hexdigest()


def verified_download(url, target, expected, length, algorithm='sha256', etag=None):
    if target.exists() and checksum(target,algorithm) == expected:
        return
    stage=target.with_suffix('.partial')
    offset=stage.stat().st_size if stage.exists() else 0
    if offset > length:
        raise ValueError('Partial file exceeds the registered source length')
    if offset < length:
        headers={'Accept-Encoding':'identity'}
        if offset:
            headers['Range']=f'bytes={offset}-'
        if etag:
            headers['If-Match']=etag
        with urlopen(Request(url,headers=headers),timeout=60) as response:
            if etag and response.headers.get('ETag') != etag:
                raise ValueError('Published dataset revision differs')
            if offset and response.status == 206:
                if response.headers.get('Content-Range') != f'bytes {offset}-{length-1}/{length}':
                    raise ValueError('Source returned a different byte range')
                mode='ab'
            elif response.status == 200:
                mode='wb'
            else:
                raise ValueError('Unexpected HTTP range response')
            with stage.open(mode) as stream:
                for chunk in iter(lambda:response.read(1 << 20),b''):
                    stream.write(chunk)
    if stage.stat().st_size!=length:
        raise ValueError('Incomplete source file remains available for resume: '+stage.name)
    if checksum(stage,algorithm)!=expected:
        # Preserve evidence of a complete failed transfer and reset the resume point.
        rejected=stage.with_name(stage.name+'.rejected-'+checksum(stage)[:16])
        stage.replace(rejected)
        raise ValueError('Checksum differs from the frozen source: '+rejected.name)
    stage.replace(target)


def restore(folder):
    folder.mkdir(exist_ok=True,parents=True)
    release=json.loads((REPO/'results/organoid_weke_source_seal.json').read_text())
    tables=json.loads((REPO/'results/organoid_weke_reference_files.json').read_text())
    archive=folder/'DrGee-v1.0.zip'
    verified_download(ZENODO,archive,release['zenodo_md5'],19908163,'md5')
    with zipfile.ZipFile(archive) as z:
        source=z.read('hongtucui-DrGee-b0f3c87/views.py')
    if hashlib.sha256(source).hexdigest()!=release['source_code_sha256']:
        raise ValueError('Archived WEKE implementation differs from the frozen code')
    (folder/'views.py').write_bytes(source)
    for name,p in tables.items():
        verified_download(p['url'],folder/(name+'.csv'),p['sha256'],p['bytes'],etag=p['etag'])
    (folder/'verified-references.json').write_text(json.dumps(tables,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    restore(parser.parse_args().folder)
