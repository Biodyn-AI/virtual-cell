"""Bounded primary annotation acquisition and exact N-terminal site mapping.

No alignment, isoform abundance, cell assignment, model or kinetic evaluation.
SHA256 values are fresh acquisition receipts, not publisher-provided checksums.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
PREFIX = CACHE/'s6k_reference_v1'
NETWORK_CAP = 128*1024
HOSTS = {'rest.uniprot.org', 'eutils.ncbi.nlm.nih.gov', 'www.ncbi.nlm.nih.gov'}


def sha(payload): return hashlib.sha256(payload).hexdigest()


def suffix_site(long, short, site, residue):
    """Map a one-based site only when the entire shorter protein is an exact suffix."""
    if (type(site) is not int or not 1 <= site <= len(short) or not long.endswith(short)
            or len(long) <= len(short) or short[site-1] != residue):
        raise ValueError('Exact N-terminal deletion and stated one-based residue required')
    offset = len(long)-len(short)
    if long[site+offset-1] != residue: raise ValueError('Mapped residue mismatch')
    return {'deleted_N_terminal_residues': offset, 'short_site': site,
            'long_site': site+offset, 'residue': residue}


def fasta(payload):
    lines = payload.decode('ascii').splitlines()
    if not lines or not lines[0].startswith('>') or any(line.startswith('>') for line in lines[1:]):
        raise ValueError('Exactly one explicit FASTA record required')
    sequence = ''.join(lines[1:])
    if not sequence or any(x not in 'ACDEFGHIKLMNPQRSTVWYBXZJUO' for x in sequence):
        raise ValueError('Literal amino-acid sequence required')
    return lines[0][1:], sequence


def genpept(payload, version, gene):
    text = payload.decode('ascii')
    identity = re.findall(r'^VERSION\s+(\S+)', text, re.M)
    length = re.findall(r'^LOCUS\s+\S+\s+(\d+) aa\b', text, re.M)
    origin_lines = [i for i, line in enumerate(text.splitlines()) if re.fullmatch(r'ORIGIN *', line)]
    lines = text.splitlines(); ends = [i for i, line in enumerate(lines) if line == '//']
    if (identity != [version] or len(length) != 1 or len(origin_lines) != 1 or len(ends) != 1
            or origin_lines[0] >= ends[0] or any(lines[ends[0]+1:])):
        raise ValueError('One versioned complete GenPept record required')
    features = '\n'.join(lines[:origin_lines[0]])
    if '/gene="'+gene+'"' not in features or '/db_xref="taxon:9606"' not in features:
        raise ValueError('Exact human gene identity required')
    sequence = re.sub(r'[ 0-9\n]', '', '\n'.join(lines[origin_lines[0]+1:ends[0]])).upper()
    if len(sequence) != int(length[0]) or any(x not in 'ACDEFGHIKLMNPQRSTVWYBXZJUO' for x in sequence):
        raise ValueError('Declared and literal amino-acid sequence differ')
    return sequence


def request_allowance(used, limit, cap=NETWORK_CAP):
    # Reserve a sentinel within the total hard cap. Never read cap+1 globally.
    if type(used) is not int or type(limit) is not int or used < 0 or limit <= 0 or used+limit+1 > cap:
        raise ValueError('Request plus sentinel must fit remaining whole-phase network cap')
    return limit+1


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, target):
        return None


def inventory_bytes(prefix):
    return sum(p.stat().st_size for p in prefix.rglob('*') if p.is_file())


def read_metered(response, cap, receipt):
    body = b''
    try:
        while len(body) < cap:
            try: chunk = response.read(min(4096, cap-len(body)))
            except http.client.IncompleteRead as error:
                body += error.partial
                raise
            if not chunk: break
            body += chunk
        return body
    finally:
        receipt.update(received_body_bytes=len(body), sha256=sha(body))


def guard():
    if CACHE.is_symlink() or CACHE.stat().st_uid != os.getuid() or CACHE.stat().st_mode & 0o777 != 0o700:
        raise ValueError('Owned700 existing source cache required')
    if inventory_bytes(CACHE)+NETWORK_CAP > 2*1024**2:
        raise ValueError('Shared source-cache2MiB cap')
    visible = inventory_bytes(ROOT)
    if visible+2*1024**2+32768 >= 1024**3:
        raise ValueError('Project cap including phase and rolling reserve')
    if shutil.disk_usage(ROOT).free-2*1024**2-NETWORK_CAP <= 1024**3:
        raise ValueError('Root filesystem floor including allocation reserve')
    memory = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                      if line.startswith('MemAvailable:')))*1024
    if memory < 6*1024**3: raise ValueError('Host memory floor')


def acquire(name, url, limit):
    """One explicit request; preserve success/failure telemetry before returning."""
    guard()
    if hasattr(os, 'sched_setaffinity'): os.sched_setaffinity(0, {0})
    if not PREFIX.exists(): PREFIX.mkdir(mode=0o700)
    if PREFIX.is_symlink() or PREFIX.stat().st_mode & 0o777 != 0o700 or PREFIX.stat().st_uid != os.getuid():
        raise ValueError('Owned700 private source prefix required')
    ledger = PREFIX/'acquisition.jsonl'
    previous = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    if any(row['name'] == name for row in previous) or Path(name).name != name or (PREFIX/name).exists():
        raise ValueError('Fresh primary output name required')
    used = sum(row['received_body_bytes'] for row in previous)
    read_cap = request_allowance(used, limit)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != 'https' or parsed.hostname not in HOSTS:
        raise ValueError('Explicit official HTTPS primary host required')
    receipt = {'name': name, 'url': url, 'limit': limit, 'received_body_bytes': 0,
               'publisher_checksum_available': False, 'accepted': False}
    body = b''
    try:
        request = urllib.request.Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'vhcell-reference-audit/1.0'})
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=30) as response:
            receipt['status'] = response.status
            receipt['headers'] = {key: value for key, value in response.headers.items()
                                  if key.lower() in {'date','last-modified','content-length','content-type',
                                                     'x-uniprot-release','x-uniprot-release-date'}}
            if response.status != 200 or response.geturl() != url:
                raise ValueError('Unredirected HTTP200 required')
            if response.headers.get('Content-Encoding', 'identity') != 'identity':
                raise ValueError('Unexpected content encoding')
            length = response.headers.get('Content-Length')
            if length and int(length) > limit: raise ValueError('Declared body exceeds per-request cap')
            body = read_metered(response, read_cap, receipt)
            if len(body) > limit: raise ValueError('Body cap exceeded; prefix is not accepted')
            if length and len(body) != int(length): raise ValueError('Incomplete declared body')
            with (PREFIX/name).open('xb') as stream: stream.write(body)
            os.chmod(PREFIX/name, 0o600)
            receipt['accepted'] = True
    except urllib.error.HTTPError as error:
        receipt['status'] = error.code
        # Redirects are rejected without reading; other primary error bodies are
        # bounded, hashed and recorded to avoid silent automatic retries.
        if error.code not in (301,302,303,307,308):
            try:
                body = read_metered(error, read_cap, receipt)
                receipt['error_preview'] = body[:160].decode('ascii', 'replace')
            except Exception as body_error:
                receipt['body_error'] = type(body_error).__name__
        error.close(); receipt['error'] = 'HTTPError:' + str(error.code)
    except Exception as error:
        receipt['error'] = type(error).__name__ + ': ' + str(error)
    with ledger.open('a') as stream: stream.write(json.dumps(receipt, separators=(',', ':'))+'\n')
    os.chmod(ledger, 0o600)
    assert sum(row['received_body_bytes'] for row in previous)+receipt['received_body_bytes'] <= NETWORK_CAP
    print(json.dumps(receipt))
    if not receipt['accepted']: raise SystemExit(1)


def summarize():
    """Authenticate cached primary bytes and seal only derived reference facts."""
    guard()
    rows = [json.loads(line) for line in (PREFIX/'acquisition.jsonl').read_text().splitlines()]
    assert len(rows) == 11 and len({row['name'] for row in rows}) == len(rows)
    total = sum(row['received_body_bytes'] for row in rows)
    assert total <= NETWORK_CAP and total+inventory_bytes(PREFIX) <= NETWORK_CAP
    for row in rows:
        if row['accepted']:
            body = (PREFIX/row['name']).read_bytes()
            assert len(body) == row['received_body_bytes'] and sha(body) == row['sha256']
            assert (PREFIX/row['name']).stat().st_mode & 0o777 == 0o600
        else:
            assert row['name'] == 'PMID1922062.xml' and row['received_body_bytes'] == 12001
            assert not (PREFIX/row['name']).exists()
    kb1 = json.loads((PREFIX/'P23443_selected.json').read_text())
    kb2 = json.loads((PREFIX/'Q9UBS0_selected.json').read_text())
    for record, accession, gene in [(kb1,'P23443','RPS6KB1'),(kb2,'Q9UBS0','RPS6KB2')]:
        assert record['entryType'] == 'UniProtKB reviewed (Swiss-Prot)'
        assert record['primaryAccession'] == accession and record['genes'][0]['geneName']['value'] == gene
        assert len(record['sequence']['value']) == record['sequence']['length']
    query = (PREFIX/'RPS6KB2_reviewed_identity.tsv').read_text().splitlines()
    assert len(query) == 2 and query[1].split('\t')[0] == 'Q9UBS0'
    versions = {row.split('\t')[0]: row.split('\t')[1:] for row in (PREFIX/'uniprot_versions.tsv').read_text().splitlines()[1:]}
    assert versions == {'Q9UBS0':['228','2','2026-11-04'],'P23443':['240','2','2026-11-04']}
    long = kb1['sequence']['value']; beta2 = kb2['sequence']['value']
    header, short = fasta((PREFIX/'P23443-2.fasta').read_bytes()); assert 'P23443-2' in header
    header, beta2_splice = fasta((PREFIX/'Q9UBS0-2.fasta').read_bytes()); assert 'Q9UBS0-2' in header
    reference = {}
    for version, gene, sequence in [('NP_003152.1','RPS6KB1',long),('NP_001258989.1','RPS6KB1',short),('NP_003943.2','RPS6KB2',beta2)]:
        body = (PREFIX/(version+'.gp')).read_bytes(); literal = genpept(body,version,gene)
        assert literal == sequence
        text = body.decode('ascii')
        reference[version] = {'gene':gene,'length':len(literal),'sequence_sha256':sha(literal.encode()),
                              'coded_by':re.findall(r'/coded_by="([^"]+)"',text),
                              'record_date':text.splitlines()[0].split()[-1],
                              'UniProt_sequence_exact_match':True}
    mapping = suffix_site(long,short,389,'T')
    assert mapping['deleted_N_terminal_residues'] == 23 and mapping['long_site'] == 412
    assert long[388] == 'Q' and len(long) == 525 and len(short) == 502
    variants = [x for x in kb1['features'] if x.get('featureId') == 'VSP_018839']
    assert len(variants) == 1 and variants[0]['location']['start']['value'] == 1 and variants[0]['location']['end']['value'] == 23
    assert variants[0]['alternativeSequence'] == {}
    site = [x for x in kb1['features'] if x['type'] == 'Modified residue' and x['location']['start']['value'] == 412]
    assert len(site) == 1 and 'Phosphothreonine' in site[0]['description']
    long_text = ' '.join((PREFIX/'NP_003152.1.gp').read_text().split())
    short_text = ' '.join((PREFIX/'NP_001258989.1.gp').read_text().split())
    assert 'p85 or alpha I' in long_text and 'p70 or alpha II' in short_text
    assert 'Region 24 /region_name="Alternative start codon"' in long_text
    assert beta2_splice == beta2[:152]+'VD' and len(beta2_splice) == 154
    assert beta2[387] == 'T' and beta2[383:389] == 'FLGFTY'
    assert not any(x['type']=='Modified residue' and x['location']['start']['value']==388 for x in kb2['features'])
    facts = {'schema':'vhcell.s6k_reference_identity.v1','reference_sequence_checks_passed':True,
             'source_model_isoform_assigned':False,'source_cell_fractions_assigned':False,
             'producer_sha256':sha(Path(__file__).read_bytes()),'test_sha256':sha((ROOT/'tests/test_s6k_reference.py').read_bytes()),
             'primary_prefix':str(PREFIX),'UniProt_release':'2026_04(04-November-2026)', 'entry_versions':versions,
             'accepted_primary_bodies':10,'failed_requests':1,'total_received_body_bytes':total,
             'private_primary_bytes_including_ledger':inventory_bytes(PREFIX),
             'network_plus_private_bytes':total+inventory_bytes(PREFIX),
             'acquisition_sha256':sha((PREFIX/'acquisition.jsonl').read_bytes()),
             'acquisition':[ {k:v for k,v in row.items() if k not in ('headers','error_preview')} for row in rows ],
             'RefSeq_sequences':reference,
             'RPS6KB1':{'gene_id':6198,'HGNC':'HGNC:10436','p85_AlphaI':{'UniProt':'P23443-1','RefSeq':'NP_003152.1','length':525,'N_terminal_extension':long[:23]},
                        'p70_AlphaII':{'UniProt':'P23443-2','RefSeq':'NP_001258989.1','length':502,'N_terminal_30':short[:30]},
                        'exact_entire_short_suffix_of_long':True,'site_mapping':mapping,
                        'canonical_coordinate389_residue':'Q','canonical412_annotation':site[0],
                        'all_retrieved_UniProt_alternative_products':kb1['comments'],
                        'alias_difference':'UniProt AlphaI synonym p80-S6K1 vs RefSeq p85; sequence identity agrees. Mass aliases are not selected physical masses.',
                        'RNA_boundary':'RefSeq records label variant1 alternative starts, but use different RNA accessions. No RNA sequences acquired or equated.'},
             'RPS6KB2':{'gene_id':6199,'HGNC':'HGNC:10437','UniProt':'Q9UBS0','RefSeq':'NP_003943.2','length':482,'N_terminal_30':beta2[:30],
                        'canonical_HM_RefSeq_CDD_range':[384,389],'literal_HM_sequence':beta2[383:389],'literal_T388':True,
                        'curated_Modified_residue_T388_present_in_retrieved_UniProt':False,
                        'isoform2':{'accession':'Q9UBS0-2','length':154,'sequence_sha256':sha(beta2_splice.encode()),'exact_form':'canonical1..152 plusVD; canonical155..482 absent'},
                        'p54_p56_reference_sequence_assignment':'not established by these selected records; isoform2 is a splice truncation, not an inferred alternative start',
                        'KB1_T389_to_KB2_phosphosite_transfer':'not established; no cross-paralog alignment or source-site assignment made'},
             'model_boundary':'Sonntag p70S6K/pT389 and P23443 annotation are compatible with short-form numbering, not evidence of source-cell isoform or total fractions. SPARCED KB1/KB2 RNA writers still share one unresolved S6K pool; no molecule, rate, activity or amount join follows.',
             'provenance_limit':'All whole-body SHA256 values are our fresh HTTPS acquisition receipts, not publisher checksum verification. RefSeq NP records propagate some UniProt features and are not independent experimental replications.',
             'tests':'6 pure tests pass after missing-module, missing-GenPept and literalORIGIN/trailing-LF precheck failures. Source bytes preserved; parser accepts standardASCII ORIGIN padding and blank lines after exactly one terminator; identity/length/residue guards retained.',
             'explicit_primary_HTTP_requests':len(rows),'model_rate_or_solver_calls':0}
    destination = ROOT/'results/s6k_reference_identity_v1.json'
    body = (json.dumps(facts,separators=(',',':'),allow_nan=False)+'\n').encode()
    with destination.open('xb') as stream: stream.write(body)
    print(json.dumps({'result':str(destination),'bytes':len(body),'sha256':sha(body),'received':total}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name'); parser.add_argument('--url'); parser.add_argument('--limit', type=int)
    parser.add_argument('--summarize', action='store_true')
    options = parser.parse_args()
    if options.summarize: summarize()
    elif options.name and options.url and options.limit: acquire(options.name, options.url, options.limit)
    else: parser.error('One explicit acquisition or summarize required')
