"""Synthetic identity and assay tests for the historical protein reference."""
import numpy as np
import pytest
from scripts.systems_protein_reference import (
    CHANNELS, annotated, assign, contrast, extract_rows, project, readback)


def gene(symbol, protein, previous='', coding=True):
    return dict(symbol=symbol, uniprot_ids=protein, status='Approved', prev_symbol=previous,
                locus_group='protein-coding gene' if coding else 'non-coding RNA')


def test_direct_symbol_precedes_previous_and_isoform_kept():
    hgnc = [gene('FZR1', 'Q9UM11', 'CDH1|FZR'), gene('CDH1', 'P12830')]
    kept, reasons = assign(hgnc, [('FZR', 'Q9UM11-2'), ('CDH1', 'P12830')])
    assert kept == {'FZR1': ('FZR', 'Q9UM11-2'), 'CDH1': ('CDH1', 'P12830')}
    assert reasons['included_previous'] == reasons['included_current'] == 1
    assert not assign(hgnc, [('CDH1', 'Q9UM11')])[0]


def test_collisions_and_unknown_proteins_excluded():
    hgnc = [gene('X', 'A12345', 'OLD|OLDX'), gene('Y', 'B12345', 'OLD'),
            gene('Z', 'C12345'), gene('Q', 'C12345'), gene('G', 'E12345', coding=False)]
    for entries in [[('X','A12345'),('OLDX','A12345-2')], [('OLD','A12345')],
                    [('Z','C12345')], [('X','A12345;B12345')], [('Y','')], [('G','E12345')],
                    [('X','B12345')], [('UNKNOWN','B12345')]]:
        kept, reasons = assign(hgnc, entries)
        assert not kept and sum(reasons.values()) == len(entries)


def test_design_reads_only_identity_fields():
    # The design must ignore any assay values, including non-UTF8 bytes.
    rows = [b'FZR1\t1\tQ9UM11\t\xff\tbad\n', b'CDH1\tunknown\tP12830\t0\n']
    assert list(project(rows)) == [('FZR1','Q9UM11'), ('CDH1','P12830')]


def metadata():
    rows = []
    for sample, tag in CHANNELS.items():
        name, hour = sample.split('_')
        rows.append(dict(plex='03_mzml', channel=tag, sample=sample, sample_name=name,
                         condition=hour, replicate='1'))
    return rows


def test_reject_swapped_metadata_or_header():
    rows = metadata()
    annotated(rows, list(CHANNELS))
    with pytest.raises(ValueError):
        annotated(rows, list(CHANNELS)[::-1])
    rows[0]['channel'], rows[1]['channel'] = rows[1]['channel'], rows[0]['channel']
    with pytest.raises(ValueError):
        annotated(rows, list(CHANNELS))


def test_ratio_orientation_masks_and_nonpaired_conditions():
    assert contrast('6', '3') == 1.
    assert contrast('2', '8') == -2.
    for value in ('0','-1','NaN','inf','','NA'):
        assert np.isnan(contrast(value,'1')) and np.isnan(contrast('1',value))
    kept = {'A': ('OLDA','P12345'), 'B': ('B','Q12345')}
    rows = [dict(Index='B',ProteinID='Q12345',NumberPSM='3',egf_1hr='1',pbs_1hr='0',
                 egf_24hr='4',pbs_24hr='8',egf_osm_1hr='8'),
            dict(Index='OLDA',ProteinID='P12345',NumberPSM='2',egf_1hr='2',pbs_1hr='1',
                 egf_24hr='12',pbs_24hr='3',egf_osm_1hr='4')]
    observed, quality = extract_rows(kept, rows)
    np.testing.assert_array_equal(observed, [[1.,2.],[np.nan,-1.]])
    np.testing.assert_array_equal(quality,[False,True])
    with pytest.raises(ValueError):
        extract_rows(kept, rows[:1])
    with pytest.raises(ValueError):
        extract_rows(kept, rows+rows)


def test_wrong_array_layout_rejected(tmp_path):
    p = tmp_path/'protein.npz'
    np.savez(p, genes=np.array(['A','B']), minutes=np.array([60,1440]), log2fc=np.ones((2,2)))
    readback(p, ['A','B'])
    with pytest.raises(ValueError):
        readback(p, ['B','A'])
    np.savez(p, genes=np.array(['A','B']), minutes=np.array([1440,60]), log2fc=np.ones((2,2)))
    with pytest.raises(ValueError):
        readback(p, ['A','B'])
    np.savez(p, genes=np.array(['A','B']), minutes=np.array([60,1440]), log2fc=np.ones((2,1)))
    with pytest.raises(ValueError):
        readback(p, ['A','B'])
