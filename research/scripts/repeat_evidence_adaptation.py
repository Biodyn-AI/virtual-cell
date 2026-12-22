"""Update the offline evidence review without modifying the archived original."""
import csv
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.repeat_evidence_review import artifact, parse, plot, read_rows, relative, select, verify

EARLIER = '9ee732a95cdc08a117fa9d7730b0a1126e5b6918da81c3d5f72b43d0ba8ad60d'
STUDIES = {
    446: ('nci_quantile','Local growth calibration','summary.csv'),
    451: ('five_continuous','Variation within reference groups','summary.csv orders.csv'),
    452: ('panel_contrast','Between-person and within-person variation','summary.csv components.csv'),
    453: ('five_hierarchical','Shared corrections by protein group','summary.csv orders.csv'),
    454: ('five_curvature','Adjusting confident and uncertain predictions','summary.csv orders.csv'),
    455: ('citrate_balance','Error correction bounds','scores.csv bounds.csv'),
    456: ('nci_strata','Are common growth weights possible?','limits.csv sensitivity.csv randomized_summary.csv'),
    457: ('five_joint_bound','How much could a fixed protein blend help?','summary.csv checks.csv'),
    458: ('five_certificate','Can the same weights pass at two sites?','summary.csv witnesses.csv'),
    459: ('five_response','Transferring prediction errors across proteins','summary.csv orders.csv'),
    460: ('citrate_local_balance','Correcting similar isotope profiles','scores.csv'),
    461: ('live_conflict','Division limits at Clemson','summary.csv conflicts.csv'),
    462: ('five_cotrain','Learning protein levels and threshold outcomes together','summary.csv orders.csv'),
    463: ('five_rank_levels','Separating ranks by threshold','summary.csv'),
    464: ('live_tail','Division limits at Granada','summary.csv conflicts.csv'),
    465: ('five_raking','Protein associations at matched marginal probabilities','summary.csv orders.csv'),
    466: ('nci_vote','Growth errors across cell lines','summary.csv support_precision.csv'),
    467: ('citrate_risk','Estimating metabolic forecast error on other donors','scores.csv rank.csv'),
    468: ('five_iterative','Updating predictions on measured examples','summary.csv orders.csv'),
    469: ('live_alarm','Two rising division warnings','comparisons.csv components.csv'),
    470: ('five_retune','Updating a network on paired examples','summary.csv orders.csv'),
    472: ('five_ordinal','Protein ranks learned from distributions','summary.csv'),
    473: ('citrate_parts','Which labeled fractions explain the deficit?','headroom.csv consistency.csv directions.csv'),
    475: ('live_switch','Division forecasts by recorded birth and warning','comparisons.csv components.csv'),
    477: ('citrate_interval','Redistributing M+1 and M+2','scores.csv diagnostic.csv'),
    479: ('live_frame','Matching earlier images','comparisons.csv components.csv'),
}


def series():
    def participant(tag,endpoint='full'):
        return relative(select(read_rows(tag,'summary.csv'),endpoint=endpoint),lambda r:r['site'])

    held = read_rows('percentile_confirmation','scores.csv')
    growth = select(read_rows('nci_vote','summary.csv'),split='date',field='full')
    citrate = select(read_rows('citrate_interval','scores.csv'),comparison='field',method='sample',margin='0.0',endpoint='TV')
    sites = {'Kidney':'Texas kidney','Michigan':'Michigan brain','Texas':'Texas lung'}
    live = select(read_rows('live_frame','comparisons.csv'),endpoint='all',contrast='full')
    roster = read_rows('five_retune','summary.csv')
    for endpoint,count in [('full',56940),('all_earlier',48510)]:
        if any(int(r['competitors'])!=count for r in select(roster,endpoint=endpoint)):
            raise ValueError('Comparator roster changed')
    return {
        'primary':relative(select(held,endpoint='field'),lambda r:r['site']+' · all'),
        'public':relative(select(held,endpoint='public_combined'),lambda r:r['site']+' · public panel'),
        'distribution':participant('panel_contrast'),
        'rank':participant('five_ordinal'),
        'rank_public':participant('five_ordinal','standard_plus_public'),
        'states':participant('five_retune'),
        'earlier':participant('five_retune','all_earlier'),
        'restricted':participant('five_retune','conventional_public_all_pairs'),
        'growth':relative(growth,lambda r:{'FF':'SRI','FG':'Pittsburgh'}[r['site']],'percent','97_5'),
        'citrate':[(sites[r['site']],float(r['gain_pct']),float(r['lower975_pct']),float(r['upper975_pct'])) for r in citrate],
        'division':[(r['site'],1.e6*float(r['gain']),1.e6*float(r['absolute_0.975_low']),
                     1.e6*float(r['absolute_0.975_high'])) for r in live],
    }


def render(links, earlier):
    panels = series()
    paired = []
    for current,previous in zip(panels.pop('states'),panels.pop('earlier'),strict=True):
        assert current[0]==previous[0]
        paired.extend([(current[0]+' · full',*current[1:]),(previous[0]+' · earlier',*previous[1:])])
    anchors = {'replication':plot(panels.pop('primary')+panels.pop('public'),3),
               'paired':plot(paired,4), 'tables':''.join(links)}
    # Some resampled competitors have no error. Use absolute Brier reductions throughout.
    anchors['division'] = plot(panels.pop('division'),1).replace('% [',' [')
    anchors.update({key:plot(rows,4 if key in ('distribution','rank') else 2) for key,rows in panels.items()})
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
