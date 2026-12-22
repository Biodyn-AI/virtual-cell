"""Update the offline evidence review without modifying the archived original."""
import csv
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.repeat_evidence_review import artifact, parse, plot, read_rows, relative, select, verify

EARLIER = 'c039e484fe70a586362e5e4142e4c3fb3037b94924761658c7c7077eeb114996'
STUDIES = {
    378: ('five_background', 'Visible query background', 'summary.csv'),
    379: ('diagonal_reliability', 'Uncertain dose measurements', 'comparisons.csv assignment.csv challenge.csv diagnostic.csv'),
    380: ('panel_opportunity', 'Limits on distribution averages', 'uncertainty.csv audit.csv markers.csv minimax.csv points.csv weights.csv'),
    381: ('five_range', 'Varying count depth', 'summary.csv'),
    383: ('panel_shift', 'Changes after forest correction', 'alignment.csv calibration.csv effects.csv directions.csv geometry.csv geometry_markers.csv markers.csv'),
    384: ('citrate_opportunity', 'Tissue differences', 'effects.csv order.csv paired.csv tissues.csv'),
    385: ('five_refits', 'Errors measured in local reference cells', 'loss.csv'),
    386: ('five_reliability', 'Learning local reliability', 'summary.csv'),
    387: ('panel_matched', 'Learning after the forest', 'summary.csv'),
    388: ('citrate_category', 'Citrate with tissue information', 'scores.csv tie.csv tie_omissions.csv'),
    389: ('five_composition', 'Relative counts and overall signal', 'summary.csv'),
    390: ('live_observation', 'Loss of live cell tracks', 'comparisons.csv assignment.csv components.csv recordings.csv'),
    391: ('five_covariance', 'Correlated marker errors', 'summary.csv'),
    392: ('nci_replicates', 'Repeated single-drug readings', 'summary.csv '+
          ' '.join(f'{site}_{kind}_individuals.csv' for site in ('FF','FG') for kind in ('date','experiment','single','multiple'))),
    393: ('five_duration', 'Duration of adaptation', 'summary.csv'),
    394: ('five_signal', 'Sharing corrections across markers', 'summary.csv'),
    395: ('live_vectors', 'Direction and recorded division', 'comparisons.csv assignment.csv recordings.csv'),
    396: ('five_readout', 'Reference measurement magnitudes', 'summary.csv'),
    397: ('citrate_carbon', 'Glutamate and a carbon transition', 'scores.csv'),
    398: ('panel_signed', 'Signed combinations of distributions', 'summary.csv'),
}


def series():
    def historical(tag, endpoint):
        return relative(select(read_rows(tag,'summary.csv'),endpoint=endpoint),lambda r:r['site'])

    def growth(field):
        rows = select(read_rows('nci_replicates','summary.csv'),split='date',field=field)
        return relative(rows,lambda r:{'FF':'SRI','FG':'Pittsburgh'}[r['site']],'percent','97_5')

    def crossed(tag, key, level, **criteria):
        rows = select(read_rows(tag,'comparisons.csv'),comparison='full',margin='0.0',**criteria)
        return [(r[key].removeprefix('history_').replace('_clean',' sensitivity'),
                 float(r['gain_pct']),float(r['lower'+level+'_pct']),float(r['upper'+level+'_pct'])) for r in rows]

    held = read_rows('percentile_confirmation','scores.csv')
    citrate = select(read_rows('citrate_carbon','scores.csv'),comparison='field',method='sample',margin='0.0')
    sites = {'Kidney':'Texas kidney','Michigan':'Michigan brain','Texas':'Texas lung'}
    return {
        'primary':relative(select(held,endpoint='field'),lambda r:r['site']+' · all'),
        'public':relative(select(held,endpoint='public_combined'),lambda r:r['site']+' · public panel'),
        'distribution':historical('panel_signed','full'),
        'previous':historical('panel_signed','previous'),
        'matched':historical('panel_matched','matched_proxy387'),
        'full':historical('five_readout','full'),
        'retrained':historical('five_readout','readout_ranks'),
        'masked':historical('five_readout','readout_masked'),
        'growth':growth('full'),
        'action':growth('nci'),
        'growth_public':growth('public_with_gates_pairs'),
        'citrate':[(sites[r['site']],float(r['gain_pct']),float(r['lower975_pct']),float(r['upper975_pct'])) for r in citrate],
        'division':crossed('live_vectors','panel','99375',subset='all'),
        'dose':crossed('diagonal_reliability','site','975',resampling='crossed'),
    }


def render(links, earlier):
    panels = series()
    anchors = {'replication':plot(panels.pop('primary')+panels.pop('public'),3),
               'tables':''.join(links)}
    anchors.update({key:plot(rows,4 if key in ('distribution','full','matched','retrained','masked','previous') else 2)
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
