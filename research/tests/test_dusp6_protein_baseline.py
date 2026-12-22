from decimal import Decimal
from pathlib import Path
import runpy

import pytest


analyze = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/check_dusp6_protein_baseline.py'))


def test_all_three_forms_contribute_and_units_cancel():
    pool = {'protein_pool_species':['MKP3','pERK_MKP3','ppERK_MKP3'],
            'initial_protein_pool_nM':2, 'cytoplasm_litre':2e-12}
    counts = analyze['baseline_comparison'](pool, Decimal('1200'), Decimal('6e23'))
    assert Decimal(counts['model_copy_equivalents']) == 2400
    assert Decimal(counts['measured_over_model']) == Decimal('0.5')
    with pytest.raises(ValueError, match='three'):
        analyze['baseline_comparison'](dict(pool,protein_pool_species=['MKP3']),Decimal(1200),Decimal('6e23'))


def test_cell_headers_prevent_picking_the_adjacent_cell_line():
    row = {'M3':'MCF10A','M5':'Ratio','N5':'CV','O5':'Cell_copy_number','A10':'DUSP6',
           'B10':'DSTNLDVLEEFGIK','C10':'PRISM','M10':'0.002','N10':'0.09','O10':'1104.39677'}
    assert analyze['observed_copies'](row) == Decimal('1104.39677')
    with pytest.raises(ValueError, match='Table S5'):
        analyze['observed_copies'](dict(row,M3='MCF7'))
    with pytest.raises(ValueError, match='positive'):
        analyze['observed_copies'](dict(row,O10='0'))
