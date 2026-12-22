import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from repeat_turnover_ghent_recent_slope import ratios


def test_select_clocks_canonical_positions_and_unique_sequences(tmp_path):
    p=tmp_path/'native.xlsx';w=Workbook();s=w.active;s.title='Table EV1A'
    s.append(['Sequence','Accession','Start','HM.4h','HM.12h','HM.24h','ML.24h','HL.24h'])
    for row in [['A','P1',1,1,3,'HELD',2,.5],['B','P1',2,1,1,'HELD',2,1],['C','P1',7,.1,.1,'HELD',2,2],
                ['D','P2',1,9,9,'HELD',2,2],['D','P1',1,9,9,'HELD',2,2]]:
        s.append(row)
    w.save(p)
    observed=ratios(p,['G','H'],{'P1':'G','P2':'H'},(4,12))
    np.testing.assert_equal(observed,[[.5,.375],[np.nan,np.nan]])
