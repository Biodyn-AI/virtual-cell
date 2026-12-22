import csv
import numpy as np
from scripts import systems_pause_profiles as p


def test_peak_is_signed_and_ties_take_the_first_observed_clock():
    matrix = np.array([[0,0,0],[.1,0.,-.1],[-.2,0.,.1]])
    peak,minute = p.peak(matrix,np.array([0,5,10]))
    np.testing.assert_equal(peak,[-.2,0.,-.1])
    np.testing.assert_equal(minute,[10,0,5])


def test_export_preserves_sign_gene_order_and_every_readout(tmp_path):
    symbols = np.array(['Z','A'])
    clocks = np.array([0,5,60,1440,2880])
    traces = {name:np.arange(10,dtype=float).reshape(5,2)*(-1)**i/31 for i,name in enumerate(p.FIELDS)}
    path = tmp_path/'test.zip'
    p.export(path,symbols,clocks,traces)
    stats = p.check(path,symbols,clocks,traces)
    assert stats['genes']==2 and stats['rows']==10
    from zipfile import ZipFile
    with ZipFile(path) as z:
        rows = list(csv.DictReader(z.read('profiles.csv').decode().splitlines()))
        summary = list(csv.DictReader(z.read('peaks.csv').decode().splitlines()))
    assert [r['gene'] for r in rows]==['Z']*5+['A']*5
    assert float(rows[-1]['protein'])==traces['protein'][-1,1]
    assert int(summary[-1]['rna_peak_minute'])==2880
