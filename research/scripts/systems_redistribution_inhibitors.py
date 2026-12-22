"""Study 807. Link public sample identities to two first-line technical schemas."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import time
from urllib.request import build_opener, Request
import zlib

from scripts.systems_redistribution_design import (
    LIMIT, NoRedirect, REPO, checked, columns, manifest, match_runs, require,
)


ROOT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-18-systems-redistribution-inhibitors')
PLAN = 'f23c7cb7a41ad5960546a986638a90297586eed1d31bc035aa62f200c15acdb9'
PRIOR = '5b776be2900e76972d85437c61ced1122a5097b1d2fbdfed97db8b1c0fd2335d'
ROSTER = '3fd534d5f5cb0475bc23414fbb1501d561629ccd1fa2a6146fee0d370f09a02c'
LINEAGE = 'bae17b7e49c3edf46a22985bc273466e426d97f403f2c89a7730b2349649bc3a'
TABLES = {'NYU':('GSE159906','PRJNA670855','GPL20301',8),
          'Montreal':('GSE344859','PRJNA1517633','GPL37309',60)}
SITES = {'NYU':2,'MontrealC':3,'MontrealD':3}


def alias(run):
    """NYU has no ENA library_name. Require the exact experiment title in both studies."""
    title = re.escape(run['sample_title'])
    match = re.fullmatch(r'.+: (GSM[0-9]+): '+title+r' Homo sapiens RNA-Seq',run['experiment_title'])
    require(match and run['library_name'] in ('',match[1]),'Conflicting ENA library')
    return match[1]


def provenance(root):
    checked(root/'plan.md',PLAN)
    checked(REPO/'docs/repeat_systems_redistribution_inhibitors_plan.md',PLAN)
    checked(REPO/'scripts/systems_redistribution_design.py',
            'b8396d6d73ec0cc11db3bc1c0ec72b504e0305b72ca004bf0438f4a988d42f53')
    old = root.with_name('2026-12-18-systems-redistribution-compounds')
    history = manifest(old/'SHA256SUMS',PRIOR)
    entries = json.loads(checked(old/'validation.json',ROSTER))
    lineage = manifest(root/'lineage.sha256',LINEAGE)
    files,used,authors = {},set(),set()
    for study,(code,project,platform,n) in TABLES.items():
        def prior(kind):
            key = code+'.'+kind+'.json'
            return json.loads(checked(old/key,history[key]))
        def records(kind):
            key = 'metadata/'+project+'.'+kind+'.json'
            return json.loads(checked(root/key,lineage[key]))['records']
        [series],samples,head = prior('self')['metadata'],prior('gsm')['metadata'],prior('head')
        [url] = series['Series_supplementary_file']
        require(series['id']==code and len(samples)==n and series['Series_platform_id']==[platform]
                and any(k.endswith('/'+project) for k in series['Series_relation'])
                and url.replace('ftp:','https:')==head['url'] and head==entries['files'][code]
                and not authors.intersection(series['Series_contributor']),'Different project or table')
        authors.update(series['Series_contributor'])
        runs = match_runs([dict(row,library_name=alias(row)) for row in records('ena')],samples,project)
        ncbi = {r['experiment']:r['values'] for r in records('ncbi')}
        require(len(ncbi)==n,'Unrecognized SRA inventory')
        filenames = {}
        for sample in samples:
            gsm = sample['id']
            run = runs[gsm]
            srx,srr = run['experiment_accession'],run['run_accession']
            keys = {gsm,srx,srr,run['sample_accession']}
            names = ncbi[srx]
            require(sample['Sample_platform_id']==[platform] and used.isdisjoint(keys)
                    and {gsm+'_r1',srx,srr}<=set(names),'Repeated or inconsistent sequencing library')
            used.update(keys)
            [filenames[gsm]] = [k for k in names if k.endswith('.fastq.gz')]
        require(len(set(filenames.values()))==n,'Duplicated input filename')
        files[study] = dict(series=code,project=project,platform=platform,
                            lab=series['Series_contact_institute'][0],width=n,url=head['url'],
                            size=int(head['headers']['Content-Length']),modified=head['headers']['Last-Modified'],
                            runs=runs,filenames=filenames,samples={r['id']:r for r in samples})
    return files,entries['samples']


def header(prefix,width):
    """Permit one output byte per step. No flush, no second line, no prefix persistence."""
    require(prefix.startswith(b'\x1f\x8b'),'Not gzip')
    inflater = zlib.decompressobj(31)
    line = bytearray()
    for _ in range(8192):
        try:
            byte = inflater.decompress(prefix,1)
        except zlib.error:
            raise ValueError('Bad compressed header') from None
        require(byte and byte!=b'\x00','Short or binary first line')
        line.extend(byte)
        if byte==b'\n':
            break
        prefix = inflater.unconsumed_tail
    else:
        raise ValueError('Header too long')
    try:
        labels = line.decode('utf-8-sig').rstrip('\r\n').split('\t')
    except UnicodeError:
        raise ValueError('Non-text first line') from None
    require(width<=len(labels)<=width+8 and sum(bool(re.search('[a-zA-Z]',v)) for v in labels)>=width,
            'Unrecognized technical header')
    return dict(header=labels,header_sha256=sha256(line).hexdigest(),delimiter='\t')


def inspect_prefix(response,entry):
    fields = response.headers
    extent = 'bytes 0-16383/'+str(entry['size'])
    require(response.status==206 and response.url==entry['url'] and entry['size']>LIMIT
            and fields.get_all('Content-Range')==[extent] and fields.get_all('Content-Length')==[str(LIMIT)]
            and fields.get_all('Last-Modified')==[entry['modified']]
            and fields.get_all('Content-Encoding',['identity'])==['identity']
            and not {'location','transfer-encoding'}.intersection(k.lower() for k in fields),
            'Changed bounded object or transfer')
    prefix = response.read(LIMIT)
    require(len(prefix)==LIMIT,'Truncated range')
    return dict(url=entry['url'],size=entry['size'],modified=entry['modified'],content_range=extent,
                etag=fields.get('ETag'),**header(prefix,entry['width']))


def collect():
    opener = build_opener(NoRedirect())
    for site,entry in provenance(ROOT)[0].items():
        path = ROOT/'metadata'/(site+'.header.json')
        if path.exists():
            continue
        time.sleep(.65)
        request = Request(entry['url'],headers={'Range':'bytes=0-16383','Accept-Encoding':'identity'})
        with opener.open(request,timeout=40) as response:
            note = inspect_prefix(response,entry)
        with path.open('x') as out:
            print(json.dumps(note,indent=2),file=out)


HEADERS = '344624a14ee3b0ff35273602965f2f2630cc03b33c9ad41dbf27a32201d91699'
BEFORE = 'a523329dce7a5b38910de4225f061236719b763106976d04460c2d80e374ebdc'
EXTRAS = ['Rapalink_Rep_1','Rapalink_Rep_2','Rapalink_total_rep_1','Rapalink_total_rep_2']


def nyu_label(title,filename):
    stem = re.fullmatch(r'(.+)_S\d+_L\d{3}_R1_001\.fastq\.gz',filename)
    def clean(name):
        return re.sub('[^a-z0-9]','',name.lower())
    require(stem and clean(stem[1])==clean(title),'Conflicting NYU title and alias')
    return stem[1].replace('-','_')


def link_nyu(header,names):
    """Diagnose the exact four unmapped columns. They fail the original all-column gate."""
    require(header[-1]=='hgnc_symbol' and len(set(header))==len(header),'NYU annotation or duplicate')
    mapped = columns(header[:-1],['gene_id',*EXTRAS],names)
    missing = sorted(set(range(1,len(header)-1))-set(mapped.values()))
    require(missing==[1,2,3,4],'Unexpected unmapped samples')
    return mapped,missing


def montreal_label(title,filename):
    """Encode the GEO title and cross-check batch, library and index with the SRA alias."""
    cell,drug,*timepoint,fraction,batch,index = title.split(', ')
    batch = batch.removeprefix('batch ')
    rep = int(index.removeprefix('biological replicate '))
    fraction_name,library = {'input RNA':('input','I'),'polysome-associated RNA':('polysome','F'),
                             'total RNA':('totalRNA','T')}[fraction]
    require(batch in ('A','B','C','D') and 1<=rep<=3,'Unexpected label')
    if batch in ('A','B'):
        require(drug=='untreated' and not timepoint and cell in ('A375','A375R') and library!='T',
                'Unrecognized baseline')
        # The excluded untreated libraries reverse the cell ordering between A and B.
        offset = 3 if (batch,cell) in {('A','A375'),('B','A375R')} else 0
    else:
        hours = '24' if library=='T' else '1'
        require(drug in ('DMSO','CR-1-31-B') and cell=='A375R' and timepoint==[hours+' h'],
                'Unexpected treatment')
        offset = 0 if drug=='DMSO' else 3
        if offset:
            drug = 'CR10nM_'+hours+'h'
    require(re.fullmatch(rf'{library}-{batch}-{rep+offset}_S\d+_R1_001\.fastq\.gz',filename),
            'Conflicting Montréal technical index')
    return f'{cell}_{drug}_{fraction_name}_batch{batch}_rep{rep}'


def balance(rows,n):
    expected = set(product(('control','treated'),('input','poly'),range(1,n+1)))
    require(len(rows)==len({r['gsm'] for r in rows})==len(expected)
            and {(r['arm'],r['fraction'],r['rep']) for r in rows}==expected,'Unbalanced design')


def check_sample(row,entry):
    gsm,site = row['gsm'],row['site']
    sample,run = entry['samples'][gsm],entry['runs'][gsm]
    drug,poly,rep = row['arm']=='treated',row['fraction']=='poly',row['rep']
    if site=='NYU':
        title = ('SBI-756' if drug else 'Vehicle')+('' if poly else ' total')+f' Rep {rep}'
        source,build,duration = 'OCI-LY1 cells','Genome_build: hg19','SBI-756 for 4 hours'
        expected = {'treatment: treated with SBI-756 for 4 hours' if drug else 'treatment: untreated',
                    'molecule: translated RNA' if poly else 'molecule: Total RNA'}
    else:
        condition = 'CR-1-31-B' if drug else 'DMSO'
        fraction = 'polysome-associated RNA' if poly else 'input RNA'
        title = f'A375R, {condition}, 1 h, {fraction}, batch {site[-1]}, biological replicate {rep}'
        source,build,duration = 'A375R','Assembly: GRCh38; Ensembl release 110','(10 nM) or matched DMSO for 1 h'
        expected = {'batch: '+site[-1],'treatment: CR-1-31-B, 10 nM, 1 h' if drug else 'treatment: DMSO vehicle, 1 h'}
    require(row['source']==entry['series'] and row['title']==title==run['sample_title']
            and row['biosample']==run['sample_accession'] and row['experiment']==run['experiment_accession']
            and sample['Sample_source_name_ch1']==[source] and build in sample['Sample_data_processing']
            and expected.issubset(sample['Sample_characteristics_ch1'])
            and duration in ' '.join(sample['Sample_treatment_protocol_ch1']),'Inconsistent designated sample')


def issue(root):
    """Replay the technical review offline. Never supply unresolved rows under samples."""
    for name,pin in manifest(root/'before_headers.sha256',BEFORE).items():
        checked(root/name,pin)
    sources,roster = provenance(root)
    require(len({r['gsm'] for r in roster})==len(roster)==32,'Different roster')
    headers = manifest(root/'headers.sha256',HEADERS)
    sites = {}
    for site,n in SITES.items():
        table = 'NYU' if site=='NYU' else 'Montreal'
        entry = sources[table]
        path = 'metadata/'+table+'.header.json'
        note = json.loads(checked(root/path,headers[path]))
        header = note['header']
        line = ('\t'.join(header)+'\n').encode()
        require(all(note[k]==entry[k] for k in ('url','size','modified')) and note['delimiter']=='\t'
                and note['header_sha256']==sha256(line).hexdigest()
                and note['content_range']=='bytes 0-16383/'+str(note['size']),'Changed header')
        identify = nyu_label if site=='NYU' else montreal_label
        labels = {gsm:identify(run['sample_title'],entry['filenames'][gsm]) for gsm,run in entry['runs'].items()}
        if site=='NYU':
            mapped,missing = link_nyu(header,labels)
            annotations = [0,len(header)-1]
        else:
            mapped = columns(header,['Geneid','Chr','Start','End','Strand','Length'],labels)
            missing,annotations = [],list(range(6))
        rows = [r for r in roster if r['site']==site]
        balance(rows,n)
        filename = note['url'].rsplit('/',1)[1]
        samples = []
        for row in rows:
            check_sample(row,entry)
            gsm = row['gsm']
            samples.append(dict(row,run=entry['runs'][gsm]['run_accession'],file=filename,
                                column=mapped[gsm],label=labels[gsm],alias=entry['filenames'][gsm]))
        sites[site] = dict(series=entry['series'],project=entry['project'],platform=entry['platform'],
                           lab=entry['lab'],units='counts',files={filename:note},annotations=annotations,
                           status='unresolved' if missing else 'ready',unmatched_columns=missing,
                           all_columns=mapped,samples=[] if missing else samples,
                           selected_mapping=samples if missing else [])
    return dict(study=807,plan=PLAN,code=sha256(Path(__file__).read_bytes()).hexdigest(),
                prior=PRIOR,lineage=LINEAGE,headers=HEADERS,before_headers=BEFORE,column_base=0,sites=sites)


if __name__=='__main__':
    print(json.dumps(issue(ROOT),indent=2,sort_keys=True,allow_nan=False))
