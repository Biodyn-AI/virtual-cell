"""Manufactured workbook and forecasts only. No published gene outcomes."""
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_golan_lavi_pulses as challenge


def forecast():
    models = {'native': {}, 'candidate': {}}
    for name, genes in models.items():
        for gene in ('FOS', 'MYC'):
            genes[gene] = {key + '_fold': [1.0] * len(minutes)
                           for key, minutes in challenge.MINUTES.items()}
    return {'models': models, 'rna_minutes': challenge.MINUTES['rna'],
            'protein_minutes': challenge.MINUTES['protein']}


def workbook(fault=None):
    # Deliberately keep the sheet IDs and the sheet filenames in different orders.
    shared = ['Time (min)', 'FOS', 'MYC', 'Exon array log2 median of mRNA fold change',
              'RPPA log2 median of protein fold change']
    rel_ns = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    stream = io.BytesIO()
    with ZipFile(stream, 'w') as archive:
        archive.writestr('xl/workbook.xml', f'<w xmlns:r="{rel_ns}"><sheets>'
                         '<sheet name="mRNA" sheetId="1" r:id="rId2"/>'
                         '<sheet name="Protein" sheetId="3" r:id="rId3"/></sheets></w>')
        archive.writestr('xl/_rels/workbook.xml.rels',
                         '<rels><rel Id="rId2" Target="worksheets/sheet2.xml"/>'
                         '<rel Id="rId3" Target="worksheets/sheet3.xml"/></rels>')
        archive.writestr('xl/sharedStrings.xml',
                         '<sst>' + ''.join(f'<si><t>{label}</t></si>' for label in shared) + '</sst>')
        for key, suffix, label_col, time_cols, unit in [
                ('rna', 2, 'B', 'CDEFGHI', 3), ('protein', 3, 'A', 'BCDEFGHIJKLMNO', 4)]:
            cells = {label_col + '2': ('s', unit), label_col + '3': ('s', 0),
                     label_col + '4': ('s', 1), label_col + '10': ('s', 2)}
            for index, (col, minute) in enumerate(zip(time_cols, challenge.MINUTES[key])):
                cells[col + '3'] = ('n', minute)
                cells[col + '4'] = ('n', 0.125 + index)
                cells[col + '10'] = ('n', 0.25 - index)
            if fault and key == 'rna':
                cells[fault[0]] = fault[1]
            xml = ''.join(f'<c r="{ref}" t="{typ}"><v>{val}</v></c>'
                          for ref, (typ, val) in cells.items())
            archive.writestr(f'xl/worksheets/sheet{suffix}.xml', '<ws>' + xml + '</ws>')
    return stream.getvalue()


def test_workbook_uses_labeled_mature_rna_and_total_protein_on_their_own_grids():
    extracted = challenge.observations(workbook())
    assert extracted['rna']['FOS'] == [0.125 + index for index in range(7)]
    assert extracted['protein']['MYC'] == [0.25 - index for index in range(14)]


@pytest.mark.parametrize('fault', [('B2', ('s', 4)), ('B4', ('s', 2)), ('D3', ('n', 99)),
                                   ('D4', ('s', 1)), ('D4', ('n', 'NaN'))])
def test_changed_headers_genes_times_and_nonnumeric_target_cells_are_rejected(fault):
    with pytest.raises(ValueError):
        challenge.observations(workbook(fault))


def test_scoring_raw_log2_rezeroes_own_baseline_and_respects_asymmetric_genes_and_grid():
    frozen = forecast()
    frozen['models']['candidate']['FOS']['rna_fold'] = [2 ** n for n in range(7)]
    scores = challenge.compare(challenge.observations(workbook()), frozen)
    fos = scores['rna']['FOS']
    assert fos['deposited_log2_fold'][0] == .125
    assert fos['observed_log2_fold'] == list(range(7))
    assert fos['scores']['candidate']['mae_log2'] == 0
    assert fos['scores']['persistence']['mae_log2'] == 1
    assert fos['scores']['no_change']['mae_log2'] == 3.5
    assert fos['scores']['candidate']['skill_vs_no_change_log2'] == 3.5
    assert fos['scores']['candidate']['skill_vs_persistence_log2'] == 1
    assert fos['scores']['native']['signed_error_log2'] == [-1, -2, -3, -4, -5, -6]
    assert scores['protein']['MYC']['scores']['native']['absolute_error_log2'] == list(range(1, 14))


@pytest.mark.parametrize('fault', ['digest', 'grid', 'baseline', 'bool', 'missing_gene', 'reserved'])
def test_invalid_forecasts_are_rejected_before_download(tmp_path, monkeypatch, fault):
    frozen = forecast()
    if fault == 'grid':
        frozen['protein_minutes'] = [0, 20]
    elif fault == 'baseline':
        frozen['models']['native']['FOS']['rna_fold'][0] = 2
    elif fault == 'bool':
        frozen['models']['native']['FOS']['rna_fold'][2] = True
    elif fault == 'missing_gene':
        del frozen['models']['candidate']['MYC']
    elif fault == 'reserved':
        frozen['models']['persistence'] = frozen['models']['native']
    source = tmp_path / 'forecast.json'
    source.write_text(json.dumps(frozen))
    digest = '0' * 64 if fault == 'digest' else challenge.sha(source.read_bytes())
    monkeypatch.setattr(challenge, 'fetch', lambda: pytest.fail('premature target access'))
    with pytest.raises(ValueError):
        challenge.evaluate(source, digest)


def test_reject_changed_archive_before_parsing(tmp_path, monkeypatch):
    source = tmp_path / 'forecast.json'
    source.write_text(json.dumps(forecast()))
    monkeypatch.setattr(challenge, 'fetch', lambda: b'changed')
    with pytest.raises(ValueError, match='WORKBOOK_SHA'):
        challenge.evaluate(source, challenge.sha(source.read_bytes()))
