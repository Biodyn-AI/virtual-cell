"""Package aggregate human-cell performance tables and a network-free reading guide."""
import csv
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

REPO = Path(__file__).resolve().parents[1]
EARLIER = 'afe3d299a2d32fc859c5c6f0b3a9737ad392a50159f08b4c2a788a032417721f'
STUDIES = {
    336: ('percentile_shrink_fit', 'Regularized protein ranks', 'scores.csv diagnostic_comparisons.csv'),
    337: ('viability_offset', 'Assay offset', 'scores.csv groups.csv'),
    338: ('viability_crossfit', 'Single-drug controls', 'comparisons.csv diagnostic.csv'),
    339: ('percentile_marker_fit', 'Marker-specific ranks', 'scores.csv diagnostic.csv ties.csv'),
    340: ('viability_runtime', 'Drug-screen software check', 'checks.json'),
    341: ('percentile_monotone', 'Ordering probabilities', 'scores.csv sensitivity.csv order_changes.csv'),
    342: ('live_phase', 'Cell-division countdown', 'comparisons.csv assignment.csv partition.csv'),
    343: ('viability_diagonal', 'Three measured combinations', 'comparisons.csv additional_measurements.csv positions.csv'),
    344: ('citrate_closure', 'Mass conservation', 'scores.csv'),
    345: ('nci_shift', 'Growth across assay ranges', 'summary.csv subgroup_contributions.csv'),
    346: ('live_dispersion', 'Division risk calibration', 'comparisons.csv assignment.csv partition.csv'),
    347: ('viability_latent', 'Single-agent noise', 'comparisons.csv diagnostic.csv'),
    348: ('distribution_calibration', 'Seven protein distributions', 'summary.csv'),
    349: ('nci_analog', 'Growth from related lines', 'summary.csv tree_summary.csv'),
    350: ('live_ordering', 'Within-image ranking', 'comparisons.csv support.csv'),
    351: ('citrate_loglinear', 'Positive citrate fractions', 'scores.csv'),
}


def artifact(tag, suffix):
    prefix = 'results/repeat_'+tag+'_'
    key = prefix+suffix
    digests = json.loads((REPO/(prefix+'recovery.json')).read_bytes())['outputs_sha256']
    payload = (REPO/key).read_bytes()
    if sha256(payload).hexdigest() != digests[key]:
        raise ValueError('Different table '+key)
    return payload


def parse(payload):
    rows = list(csv.DictReader(StringIO(payload.decode())))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError('Invalid comparison table')
    return rows


def read_rows(tag, suffix):
    return parse(artifact(tag, suffix))


def select(rows, **pairs):
    selected = [r for r in rows if all(r[k] == v for k, v in pairs.items())]
    if not selected:
        raise ValueError(f'No rows matched {pairs}')
    return selected


def style(low, high):
    return 'advantage' if low > 0 else 'loss' if high < 0 else 'uncertain'


def plot(rows, digits=2):
    """Draw signed point estimates and paired intervals on a shared zero-centered scale."""
    span = 1.05 * max(abs(v) for _, *values in rows for v in values)
    def position(x):
        return 50*(1+x/span)
    entries = []
    for label, point, low, high in rows:
        status = style(low, high)
        text = f'{point:+.{digits}f}% [{low:+.{digits}f}, {high:+.{digits}f}]'.replace('-', '−')
        bars = (f'<span class="band" aria-hidden="true"><i style="left:{position(low):.4f}%;'
                f'width:{position(high)-position(low):.4f}%"></i>'
                f'<b style="left:{position(point):.4f}%"></b></span>')
        entries.append(f'<div class="row {status}"><span>{escape(label)}</span>{bars}<strong>{text}</strong></div>')
    return '<div class="plot">'+''.join(entries)+'</div>'


def relative(rows, name, key='gain_pct', suffix='_97_5'):
    return [(name(r), float(r[key]), float(r['lower_pct'+suffix]), float(r['upper_pct'+suffix])) for r in rows]


def render(original, links):
    ranks = read_rows('percentile_confirmation', 'scores.csv')
    primary = select(ranks, endpoint='field')
    public = select(ranks, endpoint='public_combined')
    if len(primary) != 2 or len(public) != 2 or any(r['competitors'] != '112302' for r in primary):
        raise ValueError('Primary acquisition set changed')
    rankplot = plot(relative(primary, lambda r:r['site']+' · all') +
                    relative(public, lambda r:r['site']+' · public panel'), 3)
    growth = []
    for suffix, label in [('summary.csv', 'planned'), ('tree_summary.csv', 'post hoc tree')]:
        table = select(read_rows('nci_analog', suffix), split='date', field='full')
        growth += relative(table, lambda r:('SRI' if r['site']=='FF' else 'Pittsburgh')+' · '+label,
                           'percent', '97_5')
    proteins = read_rows('distribution_calibration', 'summary.csv')
    def names(r):
        return {'MGB':'Massachusetts','HCC':'UCSF trial'}.get(r['site'],r['site'])
    proteinplot = plot(relative([r for r in select(proteins, endpoint='full') if r['site']!='HCC_all'], names), 3)
    primary_old = select(original, designation='primary')
    if len(primary_old) != 8:
        raise ValueError('Expected the original four paired tasks')
    old = ''.join(f'<tr><td>{escape(r["task"])}</td><td>{escape(r["site"])}</td>'
                  f'<td>{float(r["gain_pct"]):+.2f}%</td><td>{r["gain"]} [{r["lower_99_375"]}, '
                  f'{r["upper_99_375"]}]</td></tr>' for r in primary_old)
    template = (REPO/'scripts/repeat_evidence_review.html').read_text()
    for token, value in [('rank',rankplot),('growth',plot(growth)),('protein',proteinplot),
                         ('original',old),('tables',''.join(links))]:
        if template.count('@@'+token+'@@') != 1:
            raise ValueError(token)
        template = template.replace('@@'+token+'@@', value)
    return template.encode()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.targets.append(dict(attrs)['href'])


def verify(payload, expected=None):
    if expected and sha256(payload).hexdigest() != expected:
        raise ValueError('Archive changed')
    with ZipFile(BytesIO(payload)) as archive:
        manifest = archive.read('SHA256SUMS').decode().splitlines()
        assert len(manifest)+1 == len(archive.namelist()) == len(set(archive.namelist()))
        for line in manifest:
            sha, name = line.split('  ', 1)
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert sha256(archive.read(name)).hexdigest() == sha
        links = Links()
        links.feed(archive.read('index.html').decode())
        assert links.targets and set(links.targets) <= set(archive.namelist())


def build(earlier):
    if sha256(earlier.read_bytes()).hexdigest() != EARLIER:
        raise ValueError('Different review through study 335')
    with ZipFile(earlier) as previous:
        files = {'earlier/'+name:previous.read(name) for name in previous.namelist()}
    original = parse(files['earlier/2026-12-17-locality-review/four-domain-review/original.csv'])
    links, index = [], StringIO()
    writer = csv.writer(index, lineterminator='\n')
    writer.writerow(['study','topic','file','rows','sha256'])
    for number, (tag, topic, tables) in STUDIES.items():
        anchors = []
        for suffix in tables.split():
            path = f'tables/{number}-{tag}-{suffix}'
            raw = artifact(tag,suffix)
            files[path] = raw
            count = len(parse(raw)) if path.endswith('.csv') else ''
            writer.writerow([number,topic,path,count,sha256(raw).hexdigest()])
            name = suffix.split('.')[0].replace('_',' ')
            anchors.append(f'<a href="{path}">{name} {count}</a>')
        links.append(f'<li><span>{number} · {escape(topic)}</span><div>{" · ".join(anchors)}</div></li>')
    files['tables/index.csv'] = index.getvalue().encode()
    files['index.html'] = render(original,links)
    files['SHA256SUMS'] = ''.join(f'{sha256(v).hexdigest()}  {k}\n' for k,v in files.items()).encode()
    buf = BytesIO()
    with ZipFile(buf,'w') as archive:
        for name,value in files.items():
            archive.writestr(ZipInfo(name,(2026,12,17,0,0,0)),value,compress_type=ZIP_DEFLATED)
    payload = buf.getvalue()
    verify(payload)
    return payload
