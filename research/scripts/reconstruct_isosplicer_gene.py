"""Register/run one bounded Release109 SRSF6 annotation stream, without a model.

Preparation is metadata-only. The run command must wait for root authorization
and independent review of its frozen protocol; it never writes a GTF/workbook.
"""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import urllib.request

from vhcell.isosplicer_gtf import BLOCK, reconstruct_gene

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.38_GRCh38.p12/GCF_000001405.38_GRCh38.p12_genomic.gtf.gz'
NATIVE_IDENTITY = {'compressed_bytes': 40194142, 'compressed_MD5': '870d8df5a4e1b5adf58524b9af12099c',
    'uncompressed_bytes': 1262720784, 'uncompressed_MD5': '64fadad58620b8cf0b62b98f07a7e64c',
    'uncompressed_CRC32': 'b13de3ef'}
PHASE = 'results/resource_budget_phase_v4.json'
PHASE_SHA256 = 'ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73'
LIMITS = {'CPU_affinity_count': 1, 'CPU_seconds': 240, 'external_wall_seconds': 300,
    'external_kill_after_seconds': 5, 'RAM_bytes': 256*1024**2,
    'maximum_compressed_network_bytes': 40194143, 'maximum_expanded_bytes': 1262720784,
    'compressed_chunk_bytes': BLOCK, 'expanded_chunk_bytes': BLOCK, 'GTF_line_bytes': BLOCK,
    'retained_gene_and_metadata_bytes': 128*1024, 'supporting_receipt_and_log_bytes': 32*1024,
    'maximum_project_path_visible_bytes': 1024**3, 'minimum_filesystem_free_bytes': 1024**3}
DEPENDENCIES = [
    'scripts/reconstruct_isosplicer_gene.py', 'src/vhcell/isosplicer_gtf.py',
    'tests/test_isosplicer_gtf.py', 'tests/test_isosplicer_gtf_run.py',
    'tests/test_isosplicer_gtf_quoted_notes.py', 'tests/test_isosplicer_gtf_whitespace.py',
    'src/vhcell/__init__.py', 'scripts/run_python.py', 'requirements.lock.txt', 'pyproject.toml', PHASE,
    'results/isosplicer_chromosome_notebook_source_v1.json', 'results/isosplicer_exon_notebook_source_v1.json',
    'results/isosplicer_pyranges_reference_source_v1.json',
    'results/isosplicer_ncbi_publisher_metadata_v1.json', 'results/isosplicer_ncbi_annotation_metadata_v1.json',
    'models/isosplicer_gtf_stream_protocol_v2.json', 'results/isosplicer_gtf_v2_preservation_v1.json',
    'runs/isosplicer_gtf_diagnostic_v1/diagnostic.json', 'runs/isosplicer_gtf_diagnostic_v1/offending_row.txt',
    'results/isosplicer_gtf_diagnostic_independent_review_v1.json',
    'code_history/isosplicer_gtf_190391e0a8a4f1c2d450f59c3028a63896c7c5f69fc74e4e3c6b3b40194b1074.py',
    'code_history/test_isosplicer_gtf_220e394639bf420b9bb79007cc74a14c750a40a700d13b2f2720bce135018c9d.py',
    'code_history/reconstruct_isosplicer_gene_f1b3c9145e091731142d75d87060e42c5775bf5acfd0fd1b8f6383852e656a58.py',
    'code_history/test_isosplicer_gtf_run_d4d8cd8f522eaa6b8d2cd72955b5d64397cd24dda6bb043cdff21a73dbd5aa63.py',
    'models/isosplicer_gtf_stream_protocol_v3.json', 'results/isosplicer_gtf_v3_preservation_v1.json',
    'results/isosplicer_gtf_prelaunch_independent_review_v3.json',
    'code_history/isosplicer_gtf_2216e6ab10e8b02d4b3609289a4bd40820be311649418952280cac69b46ee470.py',
    'code_history/test_isosplicer_gtf_44c8e9f9106c9ef37947a871c937fd2e677c1165b05d414c07114717dea9e997.py',
    'code_history/reconstruct_isosplicer_gene_4a670f1b87a0eb41c64010a5d9863b52e4da85a77fed2731d573bd602ffbf727.py',
    'code_history/test_isosplicer_gtf_run_412a0ea06342b7ffd8c8c1f512d0333194bf06a73ddcd76d2282d2f6700e872d.py',
    'code_history/test_isosplicer_gtf_quoted_notes_f94441670c37215a3e7028d72df234311254c21456fbfa60a5eac3ea7440ce67.py',
    'models/isosplicer_gtf_stream_protocol_v4.json', 'results/isosplicer_gtf_v4_preservation_v1.json',
    'results/isosplicer_gtf_prelaunch_independent_review_v4.json',
    'code_history/isosplicer_gtf_470b5c3911de27ecd81bb7351bb10e2b0d6b3c58b000a9cc6a6bad85c1750ea8.py',
    'code_history/reconstruct_isosplicer_gene_7f7a7f12bda82f9d8d006d9c5413c9c16ac1b6d1ce26e590a27c83d2dcfd8b9c.py',
    'code_history/test_isosplicer_gtf_run_0bffac9c11657d32c593a781595eefbd46ffed72d6a7eb5f08e820a9a4e56857.py',
    'code_history/test_isosplicer_gtf_quoted_notes_80c55c980dcb24909bb12d76d8d1d1f9c336cfdd375a8689064d7293daa13776.py',
]


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def path_for(name):
    path = ROOT/name
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError('A project-local path without a symlink alias is required')
    return path


def authenticate(pins):
    for name, expected in pins.items():
        if sha256(path_for(name).read_bytes()) != expected:
            raise ValueError('Registered input changed: '+name)


def usage():
    authenticate({PHASE: PHASE_SHA256})
    phase = json.loads(path_for(PHASE).read_text())
    visible = sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())
    free = shutil.disk_usage(ROOT).free
    if (phase['maximum_project_path_visible_bytes'] != LIMITS['maximum_project_path_visible_bytes']
            or phase['minimum_filesystem_free_bytes'] != LIMITS['minimum_filesystem_free_bytes']
            or visible+phase['reserved_future_output_bytes'] >= LIMITS['maximum_project_path_visible_bytes']
            or free-LIMITS['retained_gene_and_metadata_bytes'] <= LIMITS['minimum_filesystem_free_bytes']):
        raise ValueError('Phase4 project/free-space guard failed')
    return {'project_path_visible_bytes': visible, 'filesystem_free_bytes': free}


def fetch_chunks(url, expected_bytes, *, opener=urllib.request.urlopen):
    """Read the exact body plus at most one overlength rejection sentinel."""
    if url != URL or isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes <= 0:
        raise ValueError('The fixed publisher endpoint and positive byte length are required')
    request = urllib.request.Request(url, headers={'Accept-Encoding': 'identity'})
    with opener(request, timeout=30) as response:
        if (response.status != 200 or response.headers.get('Content-Length') != str(expected_bytes)
                or response.headers.get('Content-Encoding', 'identity') != 'identity'):
            raise ValueError('Exact publisher status/length/identity encoding required before body read')
        received = 0
        while received < expected_bytes:
            content = response.read(min(BLOCK, expected_bytes-received))
            if not content:
                raise ValueError('Truncated publisher response body')
            received += len(content)
            if received > expected_bytes:
                raise ValueError('Publisher response exceeded its exact byte length')
            yield content
        if response.read(1):
            raise ValueError('Overlong publisher response body (one-byte rejection sentinel)')


def validate_plan(plan):
    if (plan.get('schema_version') != 1 or plan.get('status') != 'FROZEN_FOR_REVIEW_NOT_EXECUTED'
            or plan.get('parser_revision') != 5
            or plan.get('source') != {'url': URL, 'identity': NATIVE_IDENTITY, 'gene_id': 'SRSF6'}
            or plan.get('limits') != LIMITS or not isinstance(plan.get('input_sha256'), dict)
            or not plan['input_sha256']):
        raise ValueError('Exact source, task, frozen registration and hard limits required')


def prepare(output):
    before = usage()
    for version, expected_sha in [(2, '95655b280a402df3a86072e89a606e1d17f00b6f9b012179b29484f1140dbf65'),
                                  (3, 'f180c750ab528a65cfbe4234f98093d8760aff847439effa30dedf844e6f690c'),
                                  (4, 'ee5f6ebbea5aa72941471cd55ca1b896d552450c4a2e4dd396e0338767622b77')]:
        old_protocol = path_for(f'models/isosplicer_gtf_stream_protocol_v{version}.json')
        if sha256(old_protocol.read_bytes()) != expected_sha:
            raise ValueError('Frozen prior protocol identity changed')
        old_pins = json.loads(old_protocol.read_text())['input_sha256']
        preserved = json.loads(path_for(f'results/isosplicer_gtf_v{version}_preservation_v1.json').read_text())
        for origin, snapshot in preserved['snapshots'].items():
            if snapshot['sha256'] != old_pins[origin] or sha256(path_for(snapshot['preserved_path']).read_bytes()) != old_pins[origin]:
                raise ValueError('Preserved source does not match its frozen protocol')
    pins = {name: sha256(path_for(name).read_bytes()) for name in DEPENDENCIES}
    authenticate(pins)
    plan = {'schema_version': 1, 'status': 'FROZEN_FOR_REVIEW_NOT_EXECUTED',
        'parser_revision': 5,
        'registered_utc': datetime.now(timezone.utc).isoformat(), 'input_sha256': pins,
        'source': {'url': URL, 'identity': NATIVE_IDENTITY, 'gene_id': 'SRSF6'}, 'phase_receipt': PHASE,
        'limits': LIMITS, 'preparation_resources': before, 'python': sys.version,
        'scope': 'One authenticated annotation stream; retain SRSF6 source rows and normalized metadata only. No FASTA, whole GTF, workbook, biological model or outcome work.',
        'source_filter': 'The24 pinned primary chromosomes; exon/gene features; Source contains BestRefSeq; exact gene_id SRSF6; more than2 selected rows.',
        'coordinate_contract': 'GTF1-based inclusive Start→Start−1; End unchanged; transcript accessions unchanged; source order and duplicate exon rows retained.',
        'attribute_contract': 'Only ASCII spaces are supported outside quoted values, including outer and key/value whitespace; an outside-quote semicolon must be followed by an ASCII space or end. No whitespace normalization is performed. Semicolons within quoted nonidentity values remain data; after the closing quote they remain delimiters. Nonidentity duplicates keep last. Conflicting, whitespace-padded, closing-quote-gap or semicolon-bearing identities, reserved columns and legacy-manufactured identity/core fragments fail closed. Empty quoted values map to NA.',
        'supported_gene_guard': 'One gene row and one primary chromosome/strand; explicit exon transcript IDs and containment. This is a strict usable-fixture guard, not an assertion that upstream accepts no other input.',
        'reference_semantics': 'PyRanges0.1.7 commit7eba62d32adf96eeb866216345eff9eb394cfda3. Its literal splitter can truncate quoted nonidentity notes/create spurious columns; v3 deliberately preserves those quoted values instead. Historical version is unpinned; no full attribute/table/workbook identity claim.',
        'equivalence_scope': 'Only the documented functional model-input predicates, literal gene/transcript identities and coordinates on the strict supported domain. Nonidentity metadata may differ from literal PyRanges; no all-attribute, all-null-column, categorical, global-shell or author-workbook equality claim.',
        'historical_grep_guard': 'For every relevant SRSF6 gene/exon/BestRefSeq row, including nonprimary rows, the historical unanchored regex match set must equal the intended exact-primary chromosome set; reject divergence. No global shell-pipeline equivalence claim.',
        'gzip_contract': 'One complete member; all compressed/decompressed byte counts, MD5s and expanded CRC must authenticate. No concatenated gzip or trailing payload.64KiB bounded inflation/line buffers.',
        'required_checks': ['All input and protocol hashes before and after; fixed endpoint/status/Content-Length before any body.',
            'Full compressed and decompressed source authentication before retaining a passing gene artifact.',
            'All rows validated under declared supported grammar; no alias/isoform remapping or biological parameter changes.',
            'No GTF/FASTA/workbook/cache or other gene rows persisted; output<=128KiB, external wrapper receipts/log<=32KiB.',
            'One CPU and address-space/CPU limits; external300s timeout+5s kill; phase4 path-visible/free guards.'],
        'test_first_history': 'Missing-module and missing-driver failures preceded implementation; only synthetic annotation/gzip/HTTP fixtures were used.',
        'v3_regressions': 'An independently reviewed369B unauthenticated diagnostic row plus synthetic quoted/unquoted and hidden-identity/core cases preceded the grammar change. Priorv2 source/failure/diagnostic evidence is preserved; no outcome fitting.',
        'v4_regressions': 'Outside-quote identity whitespace was independently shown to change literal reference values. Delimiter/end variants fail closed; safe key/value separator spacing remains supported. No source normalization or body retry.',
        'v5_regressions': 'All29 Python Unicode whitespace classes are tested across outer, key/value, quote-gap and delimiter positions. The canonical ASCII-space-only outside-values profile rejects unsupported classes; quoted nonidentity data stays literal. Tests failed before the guard. No source-body request during preparation.',
        'prior_version': 'Frozen v2/v3/v4 protocols and exact core/test/driver snapshots are authenticated as provenance. V2 rejection/diagnostic are unchanged; v3 and v4 were blocked before any body request.',
        'failure_telemetry': 'On row-specific failure, retain line number, uncompressed start/end, row length/SHA256 and received/produced counts/prefix hashes, never raw unselected rows. Publisher identity is flagged incomplete until all checks pass.',
        'no_GTF_body_read_during_preparation': True, 'notebook_outputs_inspected_or_retained': False,
        'native_SSA_or_model_calls': 0, 'experimental_validation': False,
        'execution_gate': 'Root technical authorization after independent parser/driver/protocol review. No body acquisition is authorized by preparation alone.'}
    validate_plan(plan)
    encoded = (json.dumps(plan, indent=2, allow_nan=False)+'\n').encode()
    if len(encoded) > 32768: raise ValueError('Compact registration limit exceeded')
    with path_for(output).open('xb') as stream: stream.write(encoded)
    return {'protocol': output, 'sha256': sha256(encoded), 'GTF_body_read': False}


def run(protocol, protocol_sha, output):
    authenticate({protocol: protocol_sha})
    plan = json.loads(path_for(protocol).read_text()); validate_plan(plan)
    if set(plan['input_sha256']) != set(DEPENDENCIES) or plan.get('phase_receipt') != PHASE:
        raise ValueError('Complete exact reconstruction dependency pins required')
    authenticate(plan['input_sha256']); before = usage()
    destination = path_for(output)
    if destination.exists(): raise ValueError('A fresh output directory is required')
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU, (LIMITS['CPU_seconds'], LIMITS['CPU_seconds']+5))
    resource.setrlimit(resource.RLIMIT_AS, (LIMITS['RAM_bytes'], LIMITS['RAM_bytes']))
    started = time.monotonic()
    try:
        with closing(fetch_chunks(URL, NATIVE_IDENTITY['compressed_bytes'])) as chunks:
            checked = reconstruct_gene(chunks, NATIVE_IDENTITY,
                maximum_output_bytes=LIMITS['retained_gene_and_metadata_bytes'])
        authenticate(plan['input_sha256']); authenticate({protocol: protocol_sha})
        checked['execution'] = {'protocol': protocol, 'protocol_sha256': protocol_sha,
            'input_sha256': plan['input_sha256'], 'resources_before': before, 'resources_after': usage(),
            'CPU_affinity': sorted(os.sched_getaffinity(0)), 'elapsed_seconds': time.monotonic()-started,
            'CPU_seconds': resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
            'python': sys.version, 'native_SSA_or_model_calls': 0, 'workbooks_written': 0}
        encoded = (json.dumps(checked, indent=2, allow_nan=False)+'\n').encode()
        if len(encoded) > LIMITS['retained_gene_and_metadata_bytes']:
            raise ValueError('Final retained gene/metadata artifact limit exceeded')
        destination.mkdir()
        pending = destination/'gene_rows.pending.json'
        with pending.open('xb') as stream: stream.write(encoded)
        usage()
        authenticate(plan['input_sha256']); authenticate({protocol: protocol_sha})
        pending.rename(destination/'gene_rows.json')
        return {'passed': True, 'artifact': str((destination/'gene_rows.json').relative_to(ROOT)), 'sha256': sha256(encoded)}
    except Exception as error:
        # Preserve a compact rejection without persisting unauthenticated rows.
        hashes_match = True
        try:
            authenticate(plan['input_sha256']); authenticate({protocol: protocol_sha})
        except Exception:
            hashes_match = False
        destination.mkdir(exist_ok=True)
        failure = {'passed': False, 'protocol_sha256': protocol_sha, 'error_type': type(error).__name__,
            'error': str(error), 'elapsed_seconds': time.monotonic()-started,
            'unauthenticated_gene_rows_retained': False, 'native_SSA_or_model_calls': 0,
            'stream_diagnostic': getattr(error, 'diagnostic', None),
            'input_and_protocol_hashes_match_after_failure': hashes_match}
        with (destination/'failure.json').open('x') as stream:
            json.dump(failure, stream, indent=2, allow_nan=False); stream.write('\n')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser('prepare'); preparation.add_argument('--output', required=True)
    execution = commands.add_parser('run')
    for option in ['protocol', 'protocol-sha', 'output']: execution.add_argument('--'+option, required=True)
    args = parser.parse_args()
    result = prepare(args.output) if args.command == 'prepare' else run(args.protocol, args.protocol_sha, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__': main()
