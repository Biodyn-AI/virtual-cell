"""Supplement the paragraph-only notice inventory without changing its receipt."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1/pancreas_model_0_9_6_v1/pancreas_deepa.xml')
SHA = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
EXPECTED = '77abd13a4d776fc3fd27d6be17e02ebc1e7f2f489799209ed5c5874ac6009f52'


def main():
    assert SHA(SOURCE) == EXPECTED
    ns = {'s': 'http://www.sbml.org/sbml/level3/version2/core'}
    notes = ET.fromstring(SOURCE.read_bytes()).find('s:model/s:notes', ns)
    text = ' '.join(''.join(notes.itertext()).split())
    links = sorted({e.attrib['href'] for e in notes.iter() if e.attrib.get('rel') == 'license'})
    assert links == ['http://creativecommons.org/licenses/by/4.0/']
    assert 'Copyright © 2023 Matthias König.' in text
    assert 'Creative Commons Attribution 4.0 International License' in text
    report = {'schema': 'vhcell.pancreas_notice.v1', 'source_sha256': EXPECTED,
              'producer_sha256': SHA(Path(__file__)), 'license_links': links, 'model_notes_text': text,
              'prior_receipt_limitation': 'license_paragraphs only searched p elements; the license is inline in body, so empty list does not imply absent notice',
              'calls': {'network': 0, 'rates': 0, 'model_execution': 0}}
    body = (json.dumps(report, separators=(',', ':'), ensure_ascii=False) + '\n').encode()
    assert SHA(SOURCE) == EXPECTED
    with (ROOT/'results/pancreas_notice_v1.json').open('xb') as stream:
        stream.write(body)
    print(len(body))


if __name__ == '__main__':
    main()
