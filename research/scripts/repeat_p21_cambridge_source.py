"""Acquire native imaging geometry and two prediction channels for the Cambridge screen."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
import zipfile

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json

BASE = 'https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/013/S-BIAD1013/Files/'
MIRROR = 'https://www.ebi.ac.uk/biostudies/files/S-BIAD1013/'
WORKBOOK = '37967cb57c7ae7ee2d8d100467479ed7f7024b20c9dba8deedfe3343b4217716'
FILTERS = {'1': 'BP445/45', '2': 'BP525/50', '3': 'BP600/37', '4': 'BP676/29'}


def attrs(element):
    return {k.rsplit('}', 1)[-1]: v for k, v in element.attrib.items()}


def fetch(path, relative):
    """Keep local complete bytes only; an interrupted transfer can be retried."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(7):
        url = (MIRROR if attempt in (3, 5) else BASE) + quote(relative, safe='/')
        try:
            with urlopen(Request(url, headers={'User-Agent':'Virtual-human-cell research'}), timeout=28) as response:
                body = response.read(12_000_001)
                expected = response.headers.get('Content-Length')
            if not body or len(body) > 12_000_000 or (expected and int(expected) != len(body)):
                raise ValueError(f'Incomplete transfer of {relative}')
            if relative.endswith('.tif') and body[:4] not in (b'II*\0', b'MM\0*'):
                raise ValueError(f'Unexpected image encoding for {relative}')
            if relative.endswith(('.mrf', '.mlf', '.mes', '.xml', '.ppp')):
                ET.fromstring(body)
            part = path.with_suffix(path.suffix + '.part')
            part.write_bytes(body)
            part.replace(path)
            return
        except (OSError, ValueError, ET.ParseError) as error:
            last = error
            time.sleep(min(4, .4 * (attempt + 1)))
    raise OSError(f'Could not recover {relative}: {last}')


def eligibility(book, stain='p21'):
    """Select wells without converting any measurement column, including CKI or p21."""
    if digest(book) != WORKBOOK:
        raise ValueError('Different well metadata workbook')
    cell_lines, stains, wells = defaultdict(set), defaultdict(set), defaultdict(set)
    with zipfile.ZipFile(book) as zipped:
        texts = [''.join(n.itertext()) for n in ET.fromstring(zipped.read('xl/sharedStrings.xml'))]
        with zipped.open('xl/worksheets/sheet1.xml') as sheet:
            for _, row in ET.iterparse(sheet, events=('end',)):
                if not row.tag.endswith('}row'):
                    continue
                record = {}
                for cell in row:
                    col = cell.attrib.get('r', '').rstrip('0123456789')
                    if col in {'B','C','D','F','I','J'}:
                        value = cell.findtext('{*}v')
                        if value is not None:
                            record[col] = texts[int(value)] if cell.get('t') == 's' else value
                number = int(row.get('r'))
                row.clear()
                if number <= 2 or not record.get('B'):
                    continue
                plate = record['B']
                cell_lines[plate].add(record['I'])
                if record.get('J'):
                    stains[plate].add(record['J'])
                if record.get('F') == 'PBS Control':
                    wells[plate].add(record['C'] + record['D'].zfill(2))
    if any(len(v)!=1 for v in cell_lines.values()) or any(len(v)!=1 for v in stains.values()):
        raise ValueError('Ambiguous plate line or antibody')
    positions = {(p,next(iter(cell_lines[p]))): values for p,values in wells.items() if stains[p] == {stain}}
    if sorted(sum(line == x for _, line in positions) for x in ('HMEC', 'MCF7')) != [14, 14]:
        raise ValueError('Missing source '+stain+' plates')
    return positions


def select_fields(positions):
    def ranked(prefix, choices):
        return sorted(choices, key=lambda x: hashlib.sha256(f'93|{prefix}|{x}'.encode()).digest())[:2]
    return [dict(plate=plate, line=line, well=well, field=field)
            for (plate, line), wells in sorted(positions.items())
            for well in ranked(plate, wells)
            for field in ranked(plate+'|'+well, range(1,5))]


def image_names(records, plate, well, field):
    channels = {}
    for node in records:
        a = attrs(node)
        if a.get('Type') != 'IMG' or a.get('TimePoint') != '1' or a.get('ZIndex') != '1':
            continue
        native_well = chr(64 + int(a['Row'])) + a['Column'].zfill(2)
        if native_well != well or int(a['FieldIndex']) != field:
            continue
        ch = a['Ch']
        pattern = rf'{plate}_{well}_T0001F{field:03d}L01A\d\dZ01C{int(ch):02d}\.tif'
        if ch in channels or not re.fullmatch(pattern, node.text):
            raise ValueError('Unexpected physical image identity')
        channels[ch] = dict(file=node.text, x=float(a['X']), y=float(a['Y']), z=float(a['Z']))
    if set(channels) != set(FILTERS) or len({(c['x'], c['y']) for c in channels.values()})!=1:
        raise ValueError('Unmatched channels or field coordinates')
    return channels


def native_plate(folder, plate, rows, stain='p21'):
    local = folder/'native'/plate
    prefix = stain+'/'+plate+'/'
    metadata = ['MeasurementDetail.mrf', 'MeasurementData.mlf', 'OTF_geometry_parameter.xml']
    for name in metadata:
        fetch(local/name, prefix+name)
    detail = ET.parse(local/metadata[0]).getroot()
    header = attrs(detail)
    if stain not in header['Title'].lower() or attrs(detail.find('{*}MeasurementSamplePlate'))['Name']!=plate:
        raise ValueError('Wrong physical plate or '+stain+' stain')
    settings = header['MeasurementSettingFileName']
    fetch(local/settings, prefix+settings)
    setup = [attrs(i) for i in ET.parse(local/settings).iter() if attrs(i).get('Acquisition') in FILTERS.values()]
    setup = {i['Ch']:i for i in setup if i.get('Objective')=='10x' and i.get('MethodID')=='1'}
    if {k:v['Acquisition'] for k,v in setup.items()}!=FILTERS:
        raise ValueError('Changed native filters')
    physical = {attrs(i)['Ch']:attrs(i) for i in detail.findall('{*}MeasurementChannel')}
    shapes = {(v['HorizontalPixels'],v['VerticalPixels'],v['HorizontalPixelDimension'],v['VerticalPixelDimension']) for v in physical.values()}
    if shapes != {('1276','1076','1.3','1.3')}:
        raise ValueError(('Changed image geometry', shapes))
    calibration = {}
    for item in ET.parse(local/metadata[2]).iter():
        a = attrs(item)
        if a.get('MethodID')=='1' and a.get('ObjectiveID')=='10000' and a.get('Acquisition') in FILTERS.values():
            transform = [float(a[k]) for k in 'ABCDEF'] if a['Use']=='true' else [1.,0.,0.,0.,1.,0.]
            calibration[a['Acquisition']] = transform
    if set(calibration)!=set(FILTERS.values()):
        raise ValueError('Missing 10x registration')
    records = ET.parse(local/metadata[1]).getroot()
    # The geometry certificate includes p21 file identities. Only the two inputs below are opened.
    for row in rows:
        row['channels'] = image_names(records,plate,row['well'],row['field'])
    return dict(acquisition=header['BeginTime'], instrument=header['TargetSystem'],
                dimensions=[1076,1276], pixel_um=1.3,
                cameras={k:v['CameraNumber'] for k,v in physical.items()},
                transforms=calibration, records={n:digest(local/n) for n in [*metadata,settings]}, fields=rows)


def issue(folder, source):
    positions=eligibility(source/'Primary_analysis.xlsx')
    choices=select_fields(positions)
    listing=folder/'native/p21_directory.html'
    fetch(listing,'p21/')
    available=set(re.findall(r'href="(\d+)/"',listing.read_text()))
    if available != {p for p,_ in positions}:raise ValueError('Workbook and physical p21 plates differ')
    plates=sorted(available)
    def recover(plate):
        return native_plate(folder,plate,[r for r in choices if r['plate']==plate])
    with ThreadPoolExecutor(max_workers=3) as pool:
        physical=dict(zip(plates,pool.map(recover,plates)))
    manifest=folder/'field_geometry.json'
    note=dict(plates=physical, workbook=WORKBOOK, registration=digest(folder/'registration.md'),
              field_count=len(choices), p21_values_decoded=0)
    if manifest.exists() and json.loads(manifest.read_text())!=note:raise ValueError('Changed scheduled physical fields')
    save_json(manifest,note)
    jobs = [(r['plate'],r['channels'][k]['file']) for r in choices for k in ('1','2')]
    def image(job):
        plate,name=job;p=folder/'native'/plate/name
        fetch(p,'p21/'+plate+'/'+name)
        return name,digest(p)
    with ThreadPoolExecutor(max_workers=3) as pool:
        sums=dict(pool.map(image,jobs))
    save_json(folder/'input_images.json',dict(geometry=digest(manifest),files=sums,held_p21_files=0))


if __name__ == '__main__':
    issue(Path(sys.argv[1]),Path(sys.argv[2]))
