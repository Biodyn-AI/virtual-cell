"""Download the ten public GEO input files for the locked bulk TP53 evaluation."""
import argparse
import gzip
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


FTP='https://ftp.ncbi.nlm.nih.gov/geo'


def fetch_inputs(directory):
    directory.mkdir(parents=True,exist_ok=True)
    urls=[f'{FTP}/series/GSE141nnn/GSE141989/matrix/GSE141989_series_matrix.txt.gz',
          f'{FTP}/series/GSE168nnn/GSE168752/suppl/GSE168752_GENES_counts_npc.txt.gz']
    for number,state,arm in [(5722,'diff','NTC_A'),(5723,'diff','NTC_B'),(5728,'diff','TP53_A'),(5729,'diff','TP53_B'),
                             (5738,'G1','NTC_A'),(5739,'G1','NTC_B'),(5744,'G1','TP53_A'),(5745,'G1','TP53_B')]:
        gsm=f'GSM326{number}'
        urls.append(f'{FTP}/samples/GSM3265nnn/{gsm}/suppl/{gsm}_{state}_{arm}.HTSeqCts.txt.gz')
    for url in urls:
        path=directory/url.rsplit('/',1)[-1]
        with urlopen(url,timeout=120) as response,path.with_suffix('.partial').open('wb') as out:
            copyfileobj(response,out)
        path.with_suffix('.partial').replace(path)
    # The 2.4 GB platform-family archive also bundles many unrelated studies. Stop
    # at its first complete SOFT platform table and preserve the original fields.
    path=directory/'GPL17692_platform_table.tsv.gz'
    url=f'{FTP}/platforms/GPL17nnn/GPL17692/soft/GPL17692_family.soft.gz'
    with urlopen(url,timeout=120) as response,gzip.GzipFile(fileobj=response) as stream,gzip.open(path.with_suffix('.partial'),'wb') as out:
        copying=False
        for line in stream:
            if line.startswith(b'!platform_table_end') and copying:break
            if copying:out.write(line)
            if line.startswith(b'!platform_table_begin'):copying=True
        else:raise ValueError('No complete platform table in GEO release')
    path.with_suffix('.partial').replace(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    fetch_inputs(parser.parse_args().directory)
