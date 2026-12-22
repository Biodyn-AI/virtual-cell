import csv
import json
import re
from scripts import systems_protein_competitors_report as report


def test_replicated_and_development_scores_are_distinct():
    page = report.render()
    payload = re.search('<script type="application/json" id="series">(.+?)</script>',page)
    rows = json.loads(payload[1])
    assert len(rows)==8
    assert [r['site'] for r in rows[:2]]==['UCSF','NIH']
    assert all(set(r)=={'site','public','full'} for r in rows[:2])
    with (report.ROOT/'repeat_percentile_confirmation_scores.csv').open() as f:
        expected = list(csv.DictReader(f))
    for row in rows[:2]:
        for k,endpoint in [('public','public_combined'),('full','field')]:
            source, = [v for v in expected if v['site']==row['site'] and v['endpoint']==endpoint]
            assert row[k]==[float(source[key]) for key in ('gain_pct','lower_pct_97_5','upper_pct_97_5')]
    summary = json.loads((report.ROOT/'systems_protein_competitors_summary.json').read_bytes())
    for row in rows[2:]:
        assert len(row)==5
        for key,value in summary['sites'][row['site']].items():
            assert row[key]==[value['gain'][1],*(r[1] for r in value['intervals']['97.5'])]
    assert page.count('<tr data-evidence')==10
    assert 'https://' not in page and 'http://' not in page
