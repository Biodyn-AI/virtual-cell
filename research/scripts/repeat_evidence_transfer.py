"""Update the offline evidence review without modifying the archived original."""
import csv
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.repeat_evidence_review import artifact, parse, plot, read_rows, relative, select, verify

EARLIER = 'ce744b71e8945c688c02e9d3c8a0e78ad6ee85015b911fb650897d3c1ac274e7'
STUDIES = {
    366: ('five_public','Public regressions for the five-marker panel','verification.json provenance.json'),
    399: ('five_precision','Uncertainty weighting','summary.csv'),
    400: ('five_attention','Cell-specific reference retrieval','summary.csv'),
    401: ('panel_shape','Probability-dependent adjustment','summary.csv'),
    406: ('live_pixels','Past nuclear images','comparisons.csv decomposition.csv counts.csv'),
    407: ('five_coupled','Cross-protein calibration','summary.csv'),
    408: ('five_disagreement','Reference disagreement','summary.csv'),
    409: ('live_pixel_change','Changes in nuclear images','comparisons.csv decomposition.csv counts.csv'),
    410: ('nci_partners','Partner response transfer','summary.csv'),
    411: ('live_screen','Time-specific division predictions','comparisons.csv decomposition.csv clock.csv'),
    413: ('five_capture','Shared measurement intensity','summary.csv'),
    414: ('viability_anchors','72-hour viability surfaces','comparisons.csv stress.csv'),
    415: ('five_meta','Learning through local updates','summary.csv'),
    416: ('citrate_filter','Donor influence on citrate forecasts','scores.csv paired.csv diagnosis.csv'),
    417: ('panel_spread','Personalized protein distributions','summary.csv components.csv'),
    418: ('five_joint','Joint protein measurements','summary.csv'),
    419: ('nci_normalization','Cross-drug normalization','summary.csv'),
    420: ('five_frontier','Limits on averaging rank predictors','bounds.csv sites.csv'),
    421: ('panel_graph','Visible protein neighborhoods','summary.csv components.csv'),
    422: ('live_deformation','Neighborhood deformation','comparisons.csv decomposition.csv counts.csv'),
    423: ('five_compound','Measured versus predicted ranks','summary.csv'),
    424: ('citrate_proxy','Three additional metabolites','scores.csv'),
    429: ('nci_limit','Limits on growth averages','summary.csv common.csv sensitivity.csv'),
    434: ('nci_warning','Cross-center low-growth warnings','summary.csv points.csv'),
}


def series():
    def growth(tag):
        rows = select(read_rows(tag,'summary.csv'),split='date',field='full')
        return relative(rows,lambda r:{'FF':'SRI','FG':'Pittsburgh'}[r['site']],'percent','97_5')

    held = read_rows('percentile_confirmation','scores.csv')
    citrate = select(read_rows('citrate_proxy','scores.csv'),comparison='field',method='sample',margin='0.0',endpoint='TV')
    sites = {'Kidney':'Texas kidney','Michigan':'Michigan brain','Texas':'Texas lung'}
    ranks = read_rows('five_compound','summary.csv')
    live = select(read_rows('live_deformation','comparisons.csv'),endpoint='all',contrast='full')
    viability = select(read_rows('viability_anchors','comparisons.csv'),position='disjoint',group='field')
    return {
        'primary':relative(select(held,endpoint='field'),lambda r:r['site']+' · all'),
        'public':relative(select(held,endpoint='public_combined'),lambda r:r['site']+' · public panel'),
        'distribution':relative(select(read_rows('panel_graph','summary.csv'),endpoint='full'),lambda r:r['site']),
        'rank':relative(select(ranks,endpoint='full'),lambda r:r['site']),
        'kernel':relative(select(ranks,endpoint='with_kernel'),lambda r:r['site']),
        'growth':growth('nci_normalization'),
        'warning':growth('nci_warning'),
        'viability':relative(viability,lambda r:r['site'],'percent'),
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
    anchors.update({key:plot(rows,4 if key in ('distribution','rank') else 2)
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
