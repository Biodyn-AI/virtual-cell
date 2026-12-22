import numpy as np
import pytest
from scripts.score1084 import read_table, compare


def test_headers_and_identity():
    header=['Samples','Class']+[f'{key}-13C0{k}' for key,n in [('lactate',4),('Malate',5),('citrate',7)] for k in range(n)]
    row=['sample','class']+['1']*16
    table=['\t'.join(r) for r in [header,row]]
    assert read_table(table,['sample']).shape==(1,16)
    with pytest.raises(ValueError):
        read_table(table+[table[1]],['sample'])
    with pytest.raises(ValueError):
        read_table(table,['other'])
    row[-1]='NA'
    assert np.isnan(read_table([table[0],'\t'.join(row)],['sample'])[0,-1])


def test_compare_excludes_nominee():
    row=compare(['hybrid1084','other','no_chem'],np.array([.1,.4,.2]))
    assert row['best']=='no_chem' and row['vs_best']==.5
