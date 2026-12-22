"""Export gene-level simulated changes from studies 731 and 1022 without assay measurements."""
import csv
from io import TextIOWrapper
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from scripts import systems_pause as cell
from scripts.systems_division_history import save

ISSUE = 'c51013bda8d47e07415ee50939b012d7f962b49cfc1cc1d377980dcfb822db79'
FIELDS = ('promoter','pause','travel_last','precursor','rna','protein','previous_rna','previous_protein')
READOUTS = FIELDS[-4:]
GUIDE = """Simulated EGF responses in the coupled human cell
--------------------------------------------------
These are model predictions in basal-relative log2 units. Zero means no
predicted change from the starting state. Each row describes one reference
gene. The previous columns are from study 731. All others use study 1022.

profiles.csv includes the relative promoter active fraction, paused pool,
last of four transcript transit stages, precursor RNA, mature RNA (rna)
and total protein at 16 clocks. Minutes run from stimulation through 48 h.
peaks.csv reports each largest absolute departure with the original sign
and its first observed minute. A completely flat series gives zero at zero.

These simulations use one set of upstream signals for all observations.
They do not measure molecules, establish causality or distinguish isoforms.
See docs/systems_pause_results.md for assumptions and predictive accuracy.
"""


def peak(matrix,minutes):
    if matrix.shape[0]!=len(minutes) or not np.isfinite(matrix).all():
        raise ValueError('Invalid trajectory')
    index = np.argmax(abs(matrix),axis=0)
    return matrix[index,np.arange(matrix.shape[1])],minutes[index]


def export(path,genes,minutes,traces):
    with ZipFile(path,'x') as out:
        def entry(name):
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            return TextIOWrapper(out.open(info,'w'),encoding='utf-8',newline='')
        with entry('README.txt') as stream:
            stream.write(GUIDE)
        with entry('peaks.csv') as stream:
            rows = csv.writer(stream,lineterminator='\n')
            rows.writerow(['gene',*[k+s for k in READOUTS for s in ('_peak','_peak_minute')]])
            cols = [a for k in READOUTS for a in peak(traces[k],minutes)]
            rows.writerows(zip(genes,*cols,strict=True))
        with entry('profiles.csv') as stream:
            rows = csv.writer(stream,lineterminator='\n')
            rows.writerow(['gene','minute',*FIELDS])
            curves = np.stack([traces[k].T for k in FIELDS],axis=-1)
            for gene,trajectory in zip(genes,curves,strict=True):
                rows.writerows([gene,t,*v] for t,v in zip(minutes,trajectory,strict=True))


def check(path,genes,minutes,traces):
    with ZipFile(path) as bank:
        assert bank.testzip() is None and bank.read('README.txt').decode()==GUIDE
        with bank.open('peaks.csv') as stream:
            reader = csv.DictReader(TextIOWrapper(stream))
            for i,(gene,record) in enumerate(zip(genes,reader,strict=True)):
                assert record['gene']==gene
                for field in READOUTS:
                    series = traces[field][:,i].tolist()
                    signed = max(series,key=abs)
                    assert float(record[field+'_peak'])==signed
                    assert int(record[field+'_peak_minute'])==minutes[series.index(signed)]
        with bank.open('profiles.csv') as stream:
            reader = csv.reader(TextIOWrapper(stream))
            assert next(reader)==['gene','minute',*FIELDS]
            for i,name in enumerate(genes):
                for j,minute in enumerate(minutes):
                    gene,t,*values = next(reader)
                    assert gene==name and int(t)==minute
                    assert all(float(v)==traces[k][j,i] for v,k in zip(values,FIELDS,strict=True))
            assert next(reader,None) is None
    return dict(genes=len(genes),rows=len(genes)*len(minutes),sha256=cell.digest(path))


def run():
    assert __debug__
    traces = {}
    for previous in (False,True):
        path = cell.folder('sequence-cell')/'issued' if previous else cell.HOME
        assert cell.digest(path/'issued.json')==(cell.PRIOR if previous else ISSUE)
        issue = json.loads((path/'issued.json').read_bytes())
        src = (path if previous else path/'issued')/'coupled.npz'
        assert cell.digest(src)==issue['files']['coupled.npz']
        with np.load(src) as f:
            if previous:
                np.testing.assert_equal(genes,f['genes'])
                np.testing.assert_equal(minutes,f['minutes'])
                traces.update(previous_rna=f['rna'],previous_protein=f['protein'])
            else:
                genes,minutes = f['genes'],f['minutes']
                traces.update({k:f[k] for k in FIELDS[:6] if k!='travel_last'})
                traces['travel_last'] = f['travel'][:,:,-1]
    assert len(set(genes))==19301 and len(minutes)==16
    dest = cell.HOME/'gene-profiles.zip'
    export(dest,genes,minutes,traces)
    record = check(dest,genes,minutes,traces)
    record.update(study=1022,issued=ISSUE,prior=cell.PRIOR,minutes=minutes.tolist(),fields=FIELDS)
    for k in READOUTS:
        z = abs(traces[k]).max(axis=0)
        record[k] = {str(t):int((z>t).sum()) for t in (0.,.001,.01,.1)}
    print('Profiles',save(cell.HOME/'profiles.json',record))


if __name__=='__main__':
    run()
