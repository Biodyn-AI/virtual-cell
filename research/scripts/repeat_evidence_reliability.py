"""Update the offline evidence review without modifying the archived original."""
import csv
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.repeat_evidence_review import artifact, parse, plot, read_rows, relative, select, verify

EARLIER = '6b67322f2848249673aa120c1916eb9e11249f57e00e65657cbf3e542251557e'
STUDIES = {
    425: ('five_hybrid','Combining estimates of protein ranks','summary.csv'),
    426: ('five_pattern','Joint label combinations','summary.csv orders.csv'),
    427: ('five_categorical','Learning pairs of marker states','summary.csv orders.csv'),
    428: ('five_categorical_public','Direct public classifiers','verification.json'),
    430: ('panel_components','Total protein signal and hidden count distributions','summary.csv components.csv'),
    431: ('five_comparison','Joint states against direct public methods','summary.csv orders.csv'),
    432: ('nci_mixture','Growth and a low-growth warning','summary.csv warning.csv'),
    433: ('five_conditional','References and conditional rank prediction','summary.csv'),
    435: ('five_pairwise','Ordering pairs of cells','summary.csv'),
    436: ('live_peers','Warnings in nearby cells','comparisons.csv decomposition.csv'),
    437: ('five_fusion','Separating person and cell differences','summary.csv orders.csv'),
    438: ('live_interruption','Tracking interruptions','comparisons.csv'),
    439: ('five_contextual','Confidence corrections','summary.csv orders.csv'),
    440: ('five_orders','Marker subset calibration','summary.csv orders.csv'),
    441: ('live_pool_clock','Division rates across recordings','comparisons.csv'),
    442: ('citrate_partition','Information from aspartate','scores.csv weights.csv'),
    443: ('five_bridge','Ranks from marker states','summary.csv'),
    444: ('live_sharpen','Risk redistribution','comparisons.csv risk.csv'),
    445: ('five_multilevel','Specific marker combinations and people','summary.csv orders.csv'),
    447: ('five_slopes','Transferring protein-specific corrections','summary.csv'),
    448: ('live_convex_limit','Bounds for shared division forecasts','primary.csv sensitivity.csv'),
    449: ('citrate_dispersion','Disagreement among metabolic forecasts','scores.csv cancellation.csv'),
    450: ('live_context_rate','Warning strength and rate shifts','comparisons.csv risk.csv shared.csv'),
}


def series():
    def growth(filename):
        rows = select(read_rows('nci_mixture',filename),split='date',field='full')
        return relative(rows,lambda r:{'FF':'SRI','FG':'Pittsburgh'}[r['site']],'percent','97_5')

    def participant(tag,endpoint='full'):
        return relative(select(read_rows(tag,'summary.csv'),endpoint=endpoint),lambda r:r['site'])

    held = read_rows('percentile_confirmation','scores.csv')
    citrate = select(read_rows('citrate_dispersion','scores.csv'),comparison='field',method='sample',margin='0.0',endpoint='TV')
    sites = {'Kidney':'Texas kidney','Michigan':'Michigan brain','Texas':'Texas lung'}
    live = select(read_rows('live_context_rate','comparisons.csv'),endpoint='all',contrast='full')
    return {
        'primary':relative(select(held,endpoint='field'),lambda r:r['site']+' · all'),
        'public':relative(select(held,endpoint='public_combined'),lambda r:r['site']+' · public panel'),
        'distribution':participant('panel_components'),
        'rank':participant('five_slopes'),
        'states':participant('five_multilevel'),
        'restricted':participant('five_multilevel','conventional_public_all_pairs'),
        'personal':participant('five_fusion'),
        'growth':growth('summary.csv'),
        'warning':growth('warning.csv'),
        'citrate':[(sites[r['site']],float(r['gain_pct']),float(r['lower975_pct']),float(r['upper975_pct'])) for r in citrate],
        'division':[(r['site'],1.e6*float(r['gain']),1.e6*float(r['absolute_0.99375_low']),
                     1.e6*float(r['absolute_0.99375_high'])) for r in live],
    }


def render(links, earlier):
    panels = series()
    anchors = {'replication':plot(panels.pop('primary')+panels.pop('public'),3),
               'tables':''.join(links)}
    # Undefined percentage gains in some recording draws require an absolute scale.
    anchors['division'] = plot(panels.pop('division'),1).replace('% [',' [')
    anchors.update({key:plot(rows,4 if key in ('distribution','rank','states','personal') else 2)
                    for key,rows in panels.items()})
    template = Path(__file__).with_suffix('.html').read_text()
    for key,value in anchors.items():
        token = '@@'+key+'@@'
        if template.count(token)!=1:
            raise ValueError('Missing or duplicated section '+key)
        template = template.replace(token,value)
    # Reuse the earlier offline theme and the original four-domain comparison table.
    page = earlier.decode()
    header = page[:page.index('<main>')]
    original = page[page.index('<details open>'):page.index('</details>')+len('</details>')]
    original = original.replace('href="earlier/', 'href="earlier/earlier/')
    return (header+template.replace('@@original@@',original)).encode()


def build(earlier):
    verify(earlier.read_bytes(),EARLIER)
    with ZipFile(earlier) as previous:
        files = {'earlier/'+name:previous.read(name) for name in previous.namelist()}
    links,index = [],StringIO()
    writer = csv.writer(index,lineterminator='\n')
    writer.writerow(['study','topic','file','rows','sha256'])
    for number,(tag,topic,tables) in STUDIES.items():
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
    files['index.html'] = render(links,files['earlier/index.html'])
    files['SHA256SUMS'] = ''.join(f'{sha256(v).hexdigest()}  {k}\n' for k,v in files.items()).encode()
    buf = BytesIO()
    with ZipFile(buf,'w') as archive:
        for name,value in files.items():
            archive.writestr(ZipInfo(name,(2026,12,17,0,0,0)),value,compress_type=ZIP_DEFLATED)
    payload = buf.getvalue()
    verify(payload)
    return payload
