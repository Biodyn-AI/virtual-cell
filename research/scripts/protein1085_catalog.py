"""Public GEO brief catalogs only. No supplementary files or expression tables."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

SERIES = ('GSE284075','GSE308745','GSE347367','GSE226039','GSE239452','GSE308814',
          'GSE271284','GSE297547','GSE268364','GSE246318','GSE225063','GSE273170',
          'GSE274588','GSE210943','GSE313043','GSE305370','GSE191332','GSE316096')
FIELDS = re.compile(r'^(?:\^SAMPLE|!Sample_(?:title|source_name_ch1|characteristics_ch1|'
                    r'extract_protocol_ch1|data_processing|library_strategy|contact_institute|'
                    r'series_id|supplementary_file_\d+)) = ')


def url(series):
    if series not in SERIES:
        raise ValueError('Unregistered catalog')
    return 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+series+'&targ=gsm&view=brief&form=text'


def restrict(text):
    return '\n'.join(line for line in text.splitlines() if FIELDS.match(line))+'\n'


def fetch(root):
    records = {}
    folder = root/'catalog'
    folder.mkdir()
    for series in SERIES:
        response = subprocess.run(['curl','-fsS','--max-time','25','--max-filesize','12000000',
                                   '--retry','1',url(series)],capture_output=True)
        text = restrict(response.stdout.decode('utf-8','replace'))
        if response.returncode or not text.startswith('^SAMPLE = GSM'):
            records[series] = dict(url=url(series),status='unresolved',curl=response.returncode)
        else:
            body = text.encode()
            (folder/f'{series}.txt').write_bytes(body)
            records[series] = dict(url=url(series),status='catalog only',sha256=hashlib.sha256(body).hexdigest(),
                                   samples=text.count('^SAMPLE = GSM'))
        print(series,records[series]['status'],flush=True)
        time.sleep(.5)
    with (root/'retrieval.json').open('x') as out:
        json.dump(records,out,indent=2)


if __name__=='__main__':
    fetch(Path(sys.argv[1]))
