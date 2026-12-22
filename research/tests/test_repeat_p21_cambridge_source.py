from xml.etree import ElementTree as ET

import pytest

from repeat_p21_cambridge_source import image_names, select_fields


def test_field_selection_is_blocked_by_physical_plate_and_order_independent():
    positions = {('P1', 'HMEC'): {'B04', 'B09', 'C03'},
                 ('P2', 'MCF7'): {'B04', 'B09', 'C03'}}
    chosen = select_fields(positions)
    assert chosen == select_fields(dict(reversed(list(positions.items()))))
    for plate in ('P1', 'P2'):
        selected = [(r['well'], r['field']) for r in chosen if r['plate'] == plate]
        assert len(selected) == len(set(selected)) == 4
        assert len({w for w, _ in selected}) == 2


def test_native_field_requires_matching_xy_across_physical_channels():
    root = ET.Element('records')
    for ch in range(1, 5):
        elem = ET.SubElement(root, 'MeasurementRecord', Type='IMG', Row='2', Column='4',
                             FieldIndex='1', Ch=str(ch), X='0', Y='1', Z='0',
                             TimePoint='1', ZIndex='1')
        elem.text = f'123_B04_T0001F001L01A0{ch}Z01C0{ch}.tif'
    assert image_names(root, '123', 'B04', 1)['3']['file'].endswith('C03.tif')
    root[2].set('X', '9')
    with pytest.raises(ValueError, match='coordinates'):
        image_names(root, '123', 'B04', 1)
