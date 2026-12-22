import csv
import json
import re
from scripts import systems_common_methods_report as report


def test_standalone_view_includes_every_comparison():
    page = report.render()
    payload = re.search(r'<script type="application/json" id="scores">(.+?)</script>',page)
    rows = json.loads(payload[1])
    expected = []
    for name in ('systems_round949.csv','systems_round954.csv'):
        with (report.ROOT/name).open() as f:
            expected.extend(csv.DictReader(f))
    assert len(rows)==208 and rows==expected
    assert 'https://' not in page and 'http://' not in page
    assert len({(r['study'],r['pool'],r['panel'],r['scope']) for r in rows})==208


def test_preserve_text_without_closing_embedded_data():
    raw = [{'winner':'x</script><script>1</script>'}]
    payload = report.encode(raw)
    assert '<' not in payload and json.loads(payload)==raw
