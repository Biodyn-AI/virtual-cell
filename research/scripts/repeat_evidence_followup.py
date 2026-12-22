"""Update the offline evidence review without modifying the archived original."""
import csv
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.repeat_evidence_review import artifact, parse, plot, read_rows, relative, select, verify

EARLIER = '73a2add669cc444ca4aadc34d44535a671ed1d363aad33d2cb42bae8b56ea373'
STUDIES = {
    352: ('live_conditional', 'Which cell divides', 'comparisons.csv assignment.csv rank_comparisons.csv rank_support.csv'),
    353: ('panel_pooled_pit', 'Shared protein calibration', 'summary.csv'),
    354: ('percentile_residual_forest', 'Learning rank errors from trees', 'scores.csv'),
    355: ('nci_curves', 'Growth across dose curves', 'summary.csv contributions.csv'),
    356: ('panel_odds', 'Distribution shifts and spread', 'summary.csv'),
    357: ('diagonal_response', 'Missing middle response', 'summary.csv'),
    358: ('nci_pseudo', 'Growth on a single cell line', 'summary.csv masking.csv'),
    359: ('citrate_within', 'Citrate between specimens', 'scores.csv'),
    360: ('diagonal_limits', 'Dose reporting limits', 'summary.csv'),
    361: ('panel_forest', 'Calibrating forests', 'summary.csv'),
    362: ('diagonal_shape', 'Relative dose shape', 'summary.csv diagnostic.csv'),
    363: ('panel_alternatives', 'Additional pooled controls', 'verification.json'),
    364: ('five_eligibility', 'Acquisition eligibility', 'verification.json'),
    365: ('five_rank', 'Five observed markers', 'summary.csv'),
    367: ('live_limits', 'Limits of division ranking', 'joint.csv limits.csv strata.csv support.csv'),
    368: ('five_shared', 'Sharing reference cells', 'summary.csv'),
    369: ('five_stack', 'Across-lab weights', 'summary.csv'),
    370: ('five_press', 'Reference deletion training', 'summary.csv leverage.csv'),
    371: ('live_truncation', 'Truncated cell histories', 'comparisons.csv secondary.csv assignment.csv coverage.csv'),
    372: ('five_expansion', 'Expanded training cohorts', 'sources.csv'),
    373: ('five_context', 'Reference summaries', 'summary.csv'),
    374: ('diagonal_transfer', 'Dose calibration limits', 'comparisons.csv assignment.csv without_tie.csv hindsight.csv envelopes.csv certified.json'),
    375: ('five_rotations', 'Held reference cells', 'loss.csv'),
    376: ('five_feedback', 'Measured error corrections', 'summary.csv'),
    377: ('five_opportunity', 'Marker and person variation', 'comparisons.csv paired.csv hindsight.csv breakdown.csv'),
}


def series():
    def historical(tag, endpoint):
        return relative(select(read_rows(tag,'summary.csv'),endpoint=endpoint),lambda r:r['site'])

    def crossed(tag, key, **criteria):
        rows = select(read_rows(tag,'comparisons.csv'),comparison='full',margin='0.0',**criteria)
        return [(r[key].removeprefix('history_').replace('_clean',' sensitivity'),
                 float(r['gain_pct']),float(r['lower975_pct']),float(r['upper975_pct'])) for r in rows]

    held = read_rows('percentile_confirmation','scores.csv')
    growth = select(read_rows('nci_pseudo','summary.csv'),split='date',field='full')
    citrate = select(read_rows('citrate_within','scores.csv'),endpoint='field')
    return {
        'primary':relative(select(held,endpoint='field'),lambda r:r['site']+' · all'),
        'public':relative(select(held,endpoint='public_combined'),lambda r:r['site']+' · public panel'),
        'full':historical('five_feedback','full'),
        'earlier':historical('five_feedback','earlier'),
        'ablation':historical('five_feedback','no_errors'),
        'distribution':historical('panel_forest','full'),
        'previous':historical('panel_forest','previous'),
        'growth':relative(growth,lambda r:{'FF':'SRI','FG':'Pittsburgh'}[r['site']],'percent','97_5'),
        'citrate':relative(citrate,lambda r:{'Kidney':'Texas kidney','Michigan':'Michigan brain',
                                           'Texas':'Texas lung'}[r['site']],'percent'),
        'division':crossed('live_truncation','panel',subset='all'),
        'dose':crossed('diagonal_transfer','site',resampling='crossed'),
    }


def render(links, earlier):
    panels = series()
    anchors = {'replication':plot(panels.pop('primary')+panels.pop('public'),3),
               'tables':''.join(links)}
    anchors.update({key:plot(rows,4 if key in ('distribution','earlier','full','ablation','previous') else 2)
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
