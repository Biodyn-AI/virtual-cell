"""1005 post hoc analysis from issued squared losses alone. No new forecasts."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scripts.five_expected_rank_run import checked,write
from scripts.systems_protein_specialists_direction import measure


def components(panel,names,start,nominee,cycle,without_offset,winner):
    item = measure(panel,names,start,nominee,winner)
    for key,control in [('cycle',cycle),('no_offset',without_offset)]:
        other = measure(panel,names,start,nominee,control)
        item[key] = other['alignment']
        item['check'] = max(item['check'],other['check'])
    return item


def diagnose(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = json.loads(gzip.decompress(checked(root/'scores/summary.json.gz',pin).read_bytes()))
    assert source['study']==1005
    records = {}
    center = 'distillation1005/center'
    for site,values in source['sites'].items():
        name = site+'.npy'
        panel = np.load(checked(root/'scores'/name,source['files'][name]))
        item = components(panel,source['methods'],center,'distillation1005','distillation1005/cycle',
                          'distillation1005/no_offset',values['previous']['winner'])
        assert abs(item['gain']-values[center]['gain'])<1e-13
        assert abs(item['gain']-item['gap']-values['previous']['gain'])<1e-13
        records[site] = item
    return write(root/'direction.json',dict(study=1005,score=pin,sites=records))


if __name__=='__main__':
    print(diagnose(Path(sys.argv[1]),sys.argv[2]))
