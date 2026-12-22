"""Export study 1017 division estimates using the unchanged 1011 table format."""
from pathlib import Path
import runpy

from scripts.systems_round973 import ROOT, table


# Load a private copy of the reader so the original dashboard keeps its own pins.
reader = runpy.run_path(str(Path(__file__).with_name('systems_round1011.py')))
reader['PINS'].update({
    'division_robust_issued.json': '6e91b423d6ca5a4c6e795fc70295000ac1b39f3e7645c04e37cb5146e41280d5',
    'division_robust_scores.json': 'e6a1f297dbd89ca4880962e7e6c7f5a7909e889584c9a72fdee2889ee7ddb399',
})
source = reader['source']


def comparisons():
    for row in reader['division']('robust',1017,'history1015'):
        # The previous field adds countdown_joint to the 111,156 prior rivals.
        if row['comparison']=='history1015':
            row['competitors'] = 111157
        yield row


if __name__=='__main__':
    (ROOT/'systems_round1017.csv').write_text(table(list(comparisons())))
