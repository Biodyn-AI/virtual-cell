"""Count DUSP6 transcript assignments and alignment support in ENCSR813UIT.

Run on a host with /dev/shm, network access and pysam 0.23.3. Quantification
tables and BAMs are checksum-verified. Temporary BAMs are held in RAM; only
the JSON summary is emitted.
"""
import csv
import hashlib
import io
import json
import tempfile
import urllib.request

from score_dusp6_gse282654 import need

PORTAL = 'https://www.encodeproject.org'
EXPERIMENT = 'ENCSR813UIT'
TARGET = 'ENSG00000139318'
# Exact versioned accessions have protein translations checked in GENCODE v24.
PRODUCTS = {'ENST00000279488.7': 381, 'ENST00000308385.6': 235,
            'ENST00000547291.1': 256, 'ENST00000548755.1': 117, 'ENST00000547140.1': None}
REFERENCE_URL = ('https://api.genome.ucsc.edu/getData/track?genome=hg38;'
                 'track=wgEncodeGencodeCompV29;chrom=chr12;start=89347000;end=89354000')
LIBRARIES = [
    (1, 'GSM6783217', 'ENCLB653SQB', 'ENCBS534SPQ', 'ENCFF015UVG', 'ENCFF990ZNY'),
    (2, 'GSM6783218', 'ENCLB481JDU', 'ENCBS863SFU', 'ENCFF318XTL', 'ENCFF702KGD')]


def json_url(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def portal(kind, accession):
    return json_url(f'{PORTAL}/{kind}/{accession}/?format=json')


def target_rows(payload, replicate):
    by_reference = dict.fromkeys(PRODUCTS, 0)
    selected = []
    seen = set()
    column = f'rep{replicate}{EXPERIMENT}'
    reader = csv.DictReader(io.TextIOWrapper(io.BytesIO(payload)), delimiter='\t')
    need(reader.fieldnames[-1] == column, 'LIBRARY_ID')
    for row in reader:
        gene, symbol = row['annot_gene_id'].split('.')[0], row['annot_gene_name']
        if gene != TARGET and symbol != 'DUSP6':
            continue
        need(gene == TARGET and symbol == 'DUSP6', 'TARGET_MAPPING')
        accession = row['annot_transcript_id']
        need(accession not in seen, 'DUPLICATE_TRANSCRIPT')
        seen.add(accession)
        count = int(row[column])
        need(count > 0, 'OBSERVED_READS')
        if row['transcript_novelty'] == 'Known':
            need(accession in PRODUCTS, 'UNMAPPED_KNOWN_TRANSCRIPT')
            by_reference[accession] = count
        selected.append({'transcript_id': accession, 'novelty': row['transcript_novelty'],
                         'ISM_subtype': row['ISM_subtype'], 'read_count': count,
                         'model_exons': int(row['n_exons']), 'model_length_nt': int(row['length'])})
    total = sum(x['read_count'] for x in selected)
    need(total > 0, 'NO_TARGET_OBSERVED')
    return {'total_assigned': total, 'unresolved': total - sum(by_reference.values()),
            'by_reference': by_reference, 'target_rows': selected}


def references():
    features = json_url(REFERENCE_URL)['wgEncodeGencodeCompV29']
    annotations = {}
    for row in features:
        if row['name2'] != 'DUSP6':
            continue
        need(row['name'] in PRODUCTS and row['chrom'] == 'chr12' and row['strand'] == '-', 'REFERENCE')
        starts = list(map(int, row['exonStarts'].rstrip(',').split(',')))
        ends = list(map(int, row['exonEnds'].rstrip(',').split(',')))
        annotations[row['name']] = {'aa': PRODUCTS[row['name']], 'exons': list(zip(starts, ends, strict=True)),
                                    'cds': (row['cdsStart'], row['cdsEnd'])}
    need(set(annotations) == set(PRODUCTS), 'REFERENCE_SET')
    return annotations


def blocks(start, cigar):
    """Spliced genomic blocks in 0-based half-open coordinates, allowing indels."""
    exons, edge = [], start
    for operation, length in cigar:
        if operation == 3:
            exons.append((start, edge))
            start = edge + length
            edge = start
        elif operation in (0, 2, 7, 8):
            edge += length
    return [*exons, (start, edge)]


def support(read, reference):
    expected = reference['exons']
    # Internal boundaries identify all introns; TALON's termini can be truncated.
    junctions = [(left[1], right[0]) for left, right in zip(read, read[1:])]
    canonical = [(left[1], right[0]) for left, right in zip(expected, expected[1:])]
    match = junctions == canonical
    cds_start, cds_end = reference['cds']
    spans = bool(match and reference['aa'] and read[0][0] <= cds_start and read[-1][1] >= cds_end)
    return match, spans


def read_support(stream, annotations):
    import pysam
    known = {tx: {'exact_splice_chain': 0, 'also_spans_cds': 0} for tx in annotations}
    first = min(row['exons'][0][0] for row in annotations.values())
    last = max(row['exons'][-1][1] for row in annotations.values())
    names = set()
    with pysam.AlignmentFile(stream, 'rb') as bam:
        chromosome = bam.get_tid('chr12')
        need(chromosome >= 0, 'BAM_REFERENCE')
        for read in bam:
            if (read.reference_id != chromosome or not read.is_reverse or read.is_unmapped or read.is_secondary
                    or read.is_supplementary or read.mapping_quality < 20 or read.reference_start >= last
                    or read.reference_end <= first):
                continue
            need(read.query_name not in names, 'NONUNIQUE_PRIMARY_READ')
            names.add(read.query_name)
            exons = blocks(read.reference_start, read.cigartuples)
            for tx, reference in annotations.items():
                match, span = support(exons, reference)
                known[tx]['exact_splice_chain'] += match
                known[tx]['also_spans_cds'] += span
    return {'minus_strand_primary_MAPQ20_region_reads': len(names), 'by_reference': known}


def collect():
    import pysam
    exp = portal('experiments', EXPERIMENT)
    need(exp['biosample_ontology']['term_name'] == 'MCF 10A', 'EXPERIMENT')
    annotations = references()
    report = {'experiment': EXPERIMENT, 'replication': exp['replication_type'],
              'reference_url': REFERENCE_URL, 'reference': annotations, 'pysam_version': pysam.__version__,
              'libraries': []}
    for replicate, gsm, library, biosample, quant, bam in LIBRARIES:
        bio = portal('biosamples', biosample)
        match = [r for r in exp['replicates'] if r['biological_replicate_number'] == replicate]
        need(len(match) == 1 and match[0]['technical_replicate_number'] == 1
             and match[0]['library']['accession'] == library
             and match[0]['library']['biosample']['accession'] == biosample, 'REPLICATE_IDENTITY')
        entry = {'replicate': replicate, 'gsm': gsm, 'library': library, 'biosample': biosample,
                 'treatments': bio.get('treatments'), 'biosample_summary': bio['summary'], 'files': {}}
        for file_id, expected_type in [(quant, 'transcript quantifications'), (bam, 'alignments')]:
            meta = portal('files', file_id)
            need(meta['status'] == 'released' and meta['dataset'] == '/experiments/' + EXPERIMENT + '/'
                 and meta['assembly'] == 'GRCh38' and meta['biological_replicates'] == [replicate]
                 and meta['technical_replicates'] == [f'{replicate}_1'] and meta['output_type'] == expected_type,
                 'ENCODE_FILE_IDENTITY')
            if file_id == quant:
                need(meta['genome_annotation'] == 'V29' and '/files/' + bam + '/' in meta['derived_from'], 'TALON_ORIGIN')
            url = meta['cloud_metadata']['url']
            with tempfile.TemporaryFile(dir='/dev/shm') as tmp, urllib.request.urlopen(url, timeout=120) as response:
                checksum = hashlib.md5()
                while part := response.read(1024**2):
                    tmp.write(part)
                    checksum.update(part)
                need(tmp.tell() == meta['file_size'] and checksum.hexdigest() == meta['md5sum'], 'RELEASE_CHECKSUM')
                tmp.seek(0)
                if file_id == quant:
                    entry['assignment'] = target_rows(tmp.read(), replicate)
                else:
                    entry['alignment'] = read_support(tmp, annotations)
            entry['files'][file_id] = {'url': url, 'bytes': meta['file_size'], 'md5': meta['md5sum']}
        report['libraries'].append(entry)
    return report


if __name__ == '__main__':
    print(json.dumps(collect(), indent=2, allow_nan=False))
