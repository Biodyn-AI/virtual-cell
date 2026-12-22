"""Retrospective, annotation-selected GSE24391 RNA intensity extraction.

Raw matrix/chain bytes stay in server RAM. Probe partitions precede target
values; no signal-dependent filtering, pseudocount, DABG claim or kinetic fit.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SELF = 'scripts/extract_dusp6_gse24391.py'
TEST = 'tests/test_extract_dusp6_gse24391.py'
OUTPUT = 'results/gse24391_dusp6.json'
REPORT = 'docs/GSE24391_DUSP6_MEASUREMENT.md'
TIMES = [0, 20, 40, 60, 120, 240, 480]
CORE = ['3464873', '3464874', '3464880', '3464881', '3464882']
ALT = ['3464877']
HIST_INTRON = ['3464875', '3464876', '3464878', '3464879']
SELECTED = CORE+ALT+HIST_INTRON
MATRIX = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE24nnn/GSE24391/matrix/GSE24391_series_matrix.txt.gz'
CHAIN_BASE = 'https://hgdownload.soe.ucsc.edu/goldenPath/hg18/liftOver/'
CHAIN_SHA = '5dce497acbdaee42ba03e00726bec895e69c5f22a15b7f2522e87d04d852f9aa'
CHAIN_MD5 = 'cb4ba08996a10b0ded40fae00987d1c8'
URLS = {
    'affy': 'https://api.genome.ucsc.edu/getData/track?genome=hg18;track=affyAllExonProbes;chrom=chr12;start=88265144;end=88270409',
    'refGene': 'https://api.genome.ucsc.edu/getData/track?genome=hg18;track=refGene;chrom=chr12;start=88265144;end=88270409',
    'gencode': 'https://api.genome.ucsc.edu/getData/track?genome=hg38;track=wgEncodeGencodeCompV24;chrom=chr12;start=89345000;end=89375000'}


def need(value, reason):
    if not value:
        raise ValueError(reason)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def frozen_digest():
    return sha(encoded(dict(source_sha256=sha((ROOT/SELF).read_bytes()), selected=SELECTED,
                            core=CORE, alternative=ALT, historical_introns=HIST_INTRON,
                            times_minutes=TIMES, matrix=MATRIX, chain_sha256=CHAIN_SHA)))


def chain_blocks(text):
    """UCSC chain target is hg18; query is hg38, possibly reverse-oriented."""
    blocks = []
    for line in text.splitlines():
        if line.startswith('chain '):
            h = line.split(); need(len(h) == 13 and h[4] == '+', 'CHAIN_HEADER')
            t, q = int(h[5]), int(h[10])
        elif line:
            values = list(map(int, line.split())); need(len(values) in (1, 3) and values[0] > 0, 'CHAIN_BLOCK')
            size = values[0]
            blocks.append((h[2], t, t+size, h[7], int(h[8]), h[9], q, h[12]))
            if len(values) == 3:
                t += size+values[1]; q += size+values[2]
            else:
                need(t+size == int(h[6]) and q+size == int(h[11]), 'CHAIN_END')
    return blocks


def lift(chrom, start, end, strand, blocks):
    """Require one complete gap-free block, never infer across an assembly gap."""
    hits = []
    for name, lo, hi, dest, length, orientation, query, chain_id in blocks:
        if name == chrom and lo <= start < end <= hi:
            a, b = query+start-lo, query+end-lo
            if orientation == '-': a, b = length-b, length-a
            need(orientation in ('+', '-'), 'CHAIN_STRAND')
            target_strand = strand if orientation == '+' else ('+' if strand == '-' else '-')
            hits.append([dest, a, b, target_strand])
    need(len(hits) == 1, 'UNIQUE_FULL_BLOCK')
    return hits[0]


def exons(tx):
    starts = list(map(int, tx['exonStarts'].rstrip(',').split(',')))
    ends = list(map(int, tx['exonEnds'].rstrip(',').split(',')))
    need(len(starts) == len(ends) == tx['exonCount'] and all(a < b for a, b in zip(starts, ends)), 'EXON_LAYOUT')
    return list(zip(starts, ends))


def classify(start, end, tx):
    if any(start < b and a < end for a, b in exons(tx)):
        return 'exon' if any(a <= start and end <= b for a, b in exons(tx)) else 'exon_overlap'
    return 'intron' if tx['txStart'] <= start < end <= tx['txEnd'] else 'outside'


def unambiguous_intron(start, end, strand, transcripts):
    same = [r for r in transcripts if r['strand'] == strand]
    return (any(r['name2'] == 'DUSP6' and classify(start, end, r) == 'intron' for r in same)
            and not any(classify(start, end, r).startswith('exon') for r in same))


def get(url, cap):
    with urllib.request.urlopen(url, timeout=30) as response:
        need(response.status == 200, 'HTTP_STATUS'); body = response.read(cap+1)
    need(len(body) <= cap, 'HTTP_CAP'); return body


def annotation():
    records = {}; source = {}
    for key, url in URLS.items():
        body = get(url, 1000000); records[key] = json.loads(body)
        source[key] = dict(URL=url, bytes=len(body), sha256=sha(body))
    manifest = get(CHAIN_BASE+'md5sum.txt', 100000)
    row = next(r.split() for r in manifest.decode().splitlines() if r.split()[-1] == 'hg18ToHg38.over.chain.gz')
    chain = get(CHAIN_BASE+'hg18ToHg38.over.chain.gz', 400000)
    need(row[0] == CHAIN_MD5 and hashlib.md5(chain).hexdigest() == CHAIN_MD5
         and len(chain) == 343575 and sha(chain) == CHAIN_SHA, 'PUBLISHED_CHAIN_IDENTITY')
    blocks = chain_blocks(gzip.decompress(chain).decode())
    affy = records['affy']['affyAllExonProbes']; old = records['refGene']['refGene']
    modern = records['gencode']['wgEncodeGencodeCompV24']
    need(len(affy) == 14 and len(old) == 2 and {r['name'] for r in old} == {'NM_001946', 'NM_022652'}, 'HISTORICAL_TRACK_SCOPE')
    need(len([r for r in modern if r['name2'] == 'DUSP6']) == 5, 'FIVE_GENCODE_TRANSCRIPTS')
    mapped = {}
    for p in affy:
        name = p['name'].split('|')[0]
        dest = lift(p['chrom'], p['chromStart'], p['chromEnd'], p['strand'], blocks)
        need(dest[0] == 'chr12', 'DESTINATION_CHROMOSOME')
        mapped[name] = dict(hg18=[p['chromStart'], p['chromEnd'], p['strand']], level=p['name'].split('|')[1],
            hg38=dest[1:], historical=[classify(p['chromStart'], p['chromEnd'], r) for r in old],
            gencode_v24=[classify(dest[1], dest[2], r) for r in modern if r['name2'] == 'DUSP6'],
            other_same_strand_exons=[r['name'] for r in modern if r['name2'] != 'DUSP6'
                and r['strand'] == dest[3] and classify(dest[1], dest[2], r).startswith('exon')])
    need(all(mapped[k]['hg18'][2] == '-' and set(mapped[k]['historical']) == {'exon'} for k in CORE), 'FIXED_CORE_EXONS')
    need(all(set(mapped[k]['historical']) == {'intron'} for k in HIST_INTRON), 'HISTORICAL_INTRONS')
    safe = [k for k in HIST_INTRON if unambiguous_intron(*mapped[k]['hg38'], modern)]
    need(safe == ['3464875', '3464876'], 'MODERN_PARTITION_CHANGED')
    keep = ('name', 'name2', 'strand', 'txStart', 'txEnd', 'exonCount', 'exonStarts', 'exonEnds')
    return dict(source=source, chain=dict(bytes=len(chain), sha256=sha(chain), md5=CHAIN_MD5,
        official_manifest_sha256=sha(manifest)), probes=mapped, safe_intron_candidates=safe,
        classification_orders=dict(historical=[r['name'] for r in old],
            gencode_v24=[r['name'] for r in modern if r['name2'] == 'DUSP6']),
        transcripts=[{k:r[k] for k in keep} for r in modern],
        opposite_strand_overlap='RP11-823E8.3 is plus; not a same-strand intron exclusion',
        caveat='Whole probe-set spans, not individual oligo sequence uniqueness; hg18 refGene is currently served legacy assembly annotation')


def group_summary(probes, names):
    folds = [probes[n]['fold_of_mean_intensity'] for n in names]
    def values(index, function):
        row = [f[index] for f in folds]
        return function(row) if row and all(v is not None for v in row) else None
    return dict(probes=names, median_probe_fold=[values(i, statistics.median) for i in range(7)],
                probe_fold_min=[values(i, min) for i in range(7)], probe_fold_max=[values(i, max) for i in range(7)])


def extract(stream, selected=SELECTED, expected_rows=1384231):
    ids = ['GSM'+str(i) for i in range(601318, 601339)]
    titles = [('untreated MCF10A cells ' if t == 0 else str(t)+'min EGF treated MCF10A cells ')+str(t)+r
              for t in TIMES for r in 'ABC']
    metadata = {}; header_hash = hashlib.sha256(); whole_hash = hashlib.sha256()
    probes = {}; count = expanded = 0; in_table = ended = column_header = False
    for raw in stream:
        need(len(raw) <= 1000000, 'LINE_CAP'); expanded += len(raw)
        need(expanded <= 1073741824, 'EXPANDED_CAP'); whole_hash.update(raw)
        if not in_table and not ended:
            header_hash.update(raw)
            fields = next(csv.reader([raw.decode()], delimiter='\t'))
            if raw.startswith(b'!series_matrix_table_begin'):
                need(metadata.get('!Sample_geo_accession') == [ids] and metadata.get('!Sample_title') == [titles], 'SAMPLE_ID_TIME_ORDER')
                need(metadata.get('!Sample_platform_id') == [['GPL5188']*21], 'SAMPLE_PLATFORM')
                need(['treatment time(minutes): '+str(t) for t in TIMES for _ in 'ABC'] in metadata.get('!Sample_characteristics_ch1', []), 'SAMPLE_TIMES')
                need(all('Plier + lowess' in t for t in metadata.get('!Sample_data_processing', [[]])[0]), 'SAMPLE_PROCESSING')
                in_table = True
            elif fields and fields[0].startswith('!Sample_'):
                metadata.setdefault(fields[0], []).append(fields[1:])
            continue
        if ended:
            need(not raw.strip(), 'TRAILING_MATRIX_DATA'); continue
        if raw.startswith(b'!series_matrix_table_end'):
            ended = True; in_table = False; continue
        if not column_header:
            need(next(csv.reader([raw.decode()], delimiter='\t')) == ['ID_REF']+ids, 'SAMPLE_COLUMNS')
            column_header = True; continue
        count += 1
        name = raw.partition(b'\t')[0].strip(b'"').decode()
        if name in selected:
            need(name not in probes, 'DUPLICATE_SELECTED')
            fields = next(csv.reader([raw.decode()], delimiter='\t')); need(len(fields) == 22, 'SELECTED_ROW_WIDTH')
            values = [float(x) for x in fields[1:]]; need(all(math.isfinite(v) for v in values), 'FINITE_INTENSITIES')
            means = [math.fsum(values[i:i+3])/3 for i in range(0, 21, 3)]
            folds = [v/means[0] if means[0] > 0 and v > 0 else None for v in means]
            probes[name] = dict(raw_row=raw.decode(), raw_row_sha256=sha(raw), intensities=values,
                baseline_intensities=values[:3], mean_intensity=means, fold_of_mean_intensity=folds,
                nonpositive_intensity_count=sum(v <= 0 for v in values))
    need(ended and column_header and count == expected_rows and set(probes) == set(selected), 'COMPLETE_SELECTED_MATRIX')
    return dict(sample_ids=ids, times_minutes=TIMES, biological_replicates_per_time=3,
        matrix_rows=count, probes=probes, header_sha256=header_hash.hexdigest(),
        expanded_bytes=expanded, expanded_sha256=whole_hash.hexdigest(),
        processing=metadata['!Sample_data_processing'][0][0], scale='linear lowess normalized signal intensity')


class HashReader:
    def __init__(self, response):
        self.response = response; self.digest = hashlib.sha256(); self.count = 0

    def read(self, size=-1):
        body = self.response.read(size); self.count += len(body); self.digest.update(body)
        need(self.count <= 139429326, 'COMPRESSED_CAP'); return body


def run(seal):
    need(seal == frozen_digest() and ROOT == Path('/home/ubuntu/virtual-human-cell'), 'FROZEN_SERVER_RUN')
    need(not (ROOT/OUTPUT).exists(), 'FRESH_RESULT')
    os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); resource.setrlimit(resource.RLIMIT_CPU, (120, 121))
    started = time.monotonic()
    def guard(*args):
        need(time.monotonic()-started < 600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < 536870912, 'RESOURCE_LIMIT')
    signal.signal(signal.SIGALRM, guard); signal.setitimer(signal.ITIMER_REAL, 5, 5)
    try:
        ann = annotation(); selection_sha = sha(encoded(ann))
        print('Annotation-only selection SHA '+selection_sha, file=sys.stderr, flush=True)
        with urllib.request.urlopen(MATRIX, timeout=30) as response:
            need(response.status == 200 and int(response.headers['Content-Length']) == 139429326, 'MATRIX_DECLARED_SIZE')
            reader = HashReader(response)
            with gzip.GzipFile(fileobj=reader) as stream: result = extract(stream)
            need(reader.read(1) == b'' and reader.count == 139429326, 'MATRIX_EOF_SIZE')
        result.update(schema='gse24391_dusp6_measurement_v1', retrospective=True,
            frozen_source_protocol_sha256=seal, annotation=ann, annotation_selection_sha256=selection_sha,
            prior_publication_failure=dict(source_sha256='5814279c99f791d80407ea5d9b3730b172a97cf1b2d52e71811344b03340c654',
                source_protocol_sha256='355ac569ef50fb224cf81ab93ecf11f2ae6e20ea5ee8f3b037aaf995121f1684',
                reason='COMPLETE_SCOPE_WITH_REPORT_RESERVE', raw_persisted=False, numerical_selection_changed=False),
            matrix_URL=MATRIX, compressed_bytes=reader.count, compressed_sha256=reader.digest.hexdigest(),
            fixed_core_exon_proxy=group_summary(result['probes'], CORE), alternative_exon=group_summary(result['probes'], ALT),
            annotation_safe_intron_candidates=group_summary(result['probes'], ann['safe_intron_candidates']),
            DABG_available=False, intron_above_background_claimed=False, mature_RNA_specificity_claimed=False,
            kinetic_rate_inferred=False, same_time_vehicle_available=False, fit=False, pseudocount=None,
            method='Per probe mean of three linear intensities divided by own three-sample baseline mean; across-probe median/min/max descriptive, not CI',
            biology='MCF10A biological triplicates; 24h without EGF then24h DMEM/F12+1%horse serum; 20ng/ml EGF',
            original_supplement_sha256='d7e21d6b10f02b6cb6d81de075221263d92230a4c33effe0a92a7b9cd23fd892',
            native_dose_note='Native testModel STIMligs and ConcentrationRHS accept concentrations directly; no ng/ml converter. Nominal3.12nM follows separate10ng/ml=1.56nM convention, not verified original2011 reagent mass.',
            native_comparison_run=False, raw_matrix_persisted=False,
            resources=dict(wall_seconds=time.monotonic()-started, CPU_seconds=sum(resource.getrusage(resource.RUSAGE_SELF)[:2]),
                           maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        guard(); need(seal == frozen_digest(), 'SOURCE_UNCHANGED')
        body = encoded(result)
        need(sum((ROOT/n).stat().st_size for n in (SELF, TEST))+len(body)+2048 <= 49152, 'COMPLETE_SCOPE_WITH_REPORT_RESERVE')
        with (ROOT/OUTPUT).open('xb') as stream: need(stream.write(body) == len(body), 'COMPLETE_WRITE')
        return result
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--run':
        result = run(sys.argv[2]); print(json.dumps(dict(probes=len(result['probes']), output=OUTPUT, sha256=sha((ROOT/OUTPUT).read_bytes()))))
    else:
        print(json.dumps(dict(frozen_source_protocol_sha256=frozen_digest(), selected_probes=SELECTED,
                              modern_introns_expected=['3464875', '3464876'], times_minutes=TIMES)))
