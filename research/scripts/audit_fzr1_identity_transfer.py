"""Trace the ambiguous Cdh1 rate and test two separately identified human RNAs."""
import argparse
import csv
import gzip
import io
from itertools import product
import json
from math import isclose, log
from pathlib import Path
import tarfile

from audit_cdh1_fzr1_transfer import TARGETS, projections
from audit_myc_protein_turnover import TABLES
from forecast_foxo3_occupancy_pulse import pulse_stock
from score_flat90_pol2 import SAMPLES, library, region_curve, windows
from score_gupta_rna_stock import TIMES, aggregate_transcripts, evaluate, guide_contrasts, median_ratio_factors
from quantify_gupta_full_libraries import checksum
from zeisel_precursor import ROOT

SOURCES = {
    'S1.xlsx': '9bf2f02106b5a8317a50723bf218cf68aca002751b8e18edee9362ab4396bd86',
    'S2.xlsx': '9099ab2924bff9837d2f97db1ee8b627ec132dfea82d5093052380722ac39275',
    '41586_2011_BFnature10098_MOESM304_ESM.xls': '5343f73b4014a21c2b03630a579e95dabbf8b3c44f5ff0515db0df292abc12cd',
}
MASTER = ROOT/'runs/bouhaddou2018_master_workbooks_v1/master_MCF10A.xlsx'
PLAN = ROOT/'docs/FZR1_IDENTITY_TRANSFER_PROTOCOL.md'
FREEZE = ROOT/'results/fzr1_occupancy_freeze.json'


def find_mouse_cofactor(header, rows):
    """The historical protein description includes Cdh1, while its gene field identifies Fzr1."""
    ids = ['Gene Names','Refseq mRNA ID','MGI ID']
    columns = [header.index(c) for c in ids]
    matches = [row for row in rows if 'Fzr1' in row[columns[0]].split(';')]
    if len(matches) != 1 or [matches[0][i] for i in columns[1:]] != ['NM_019757','MGI:1926790']:
        raise ValueError('No unique Fzr1 row with the registered RefSeq and MGI identifiers')
    return [matches[0][header.index(f'mRNA half-life {s} [h]')] for s in ('experiment','replicate','average')]


def donor_component(counts, scales, hours, continuation, omit):
    measured = region_curve(counts, scales, 10, omit=omit)
    return None if any(v is None for v in measured) else pulse_stock(measured, 60*hours, continuation)


def ancestry(directory, renewal):
    # Excel readers are needed only by the retrospective source extraction.
    import xlrd
    from openpyxl import load_workbook

    for name, digest in SOURCES.items():
        if checksum(directory/name) != digest:
            raise ValueError('Changed primary source ' + name)
    if checksum(MASTER) != '9481bcd66a709a30982fbb0b682ad23ebda1462ccc3cefbd11a8999d5be48481':
        raise ValueError('Changed executable source workbook')
    mouse = xlrd.open_workbook(str(directory/'41586_2011_BFnature10098_MOESM304_ESM.xls')).sheet_by_index(0)
    half = find_mouse_cofactor(mouse.row_values(0), (mouse.row_values(i) for i in range(1, mouse.nrows)))
    master, = [r for r in load_workbook(MASTER, read_only=True, data_only=True)['gene'].values if r[0]=='CDH1']
    published, = [r for r in load_workbook(directory/'S1.xlsx', read_only=True, data_only=True).active.values if r[0]=='CDH1']
    laws = [r[0] for r in load_workbook(directory/'S2.xlsx', read_only=True, data_only=True).active.values
            if 'cdh1' in str(r[0]).lower() and r[3]=='Gerard & Goldbeter, 2009']
    with (ROOT/'data/sparced/input_files/OmicsData.txt').open() as stream:
        omics, = [r for r in csv.DictReader(stream,delimiter='\t') if r['gene']=='CDH1']
    if (half[-1] != master[6] or not isclose(log(2)/(3600*half[-1]), master[12]) or
        not isclose(master[12], float(omics['kTCd']), rel_tol=.001) or
        [int(omics[k]) for k in ('Exp RNA','Exp Protein')] != list(master[4:6]) or
        published[3:8] != ('NA',)*5 or len(laws)!=7):
        raise ValueError('Archived rate, stocks, missing fields or topology do not match the source trace')
    # The FZR1 half-time row lacks a gene symbol. Join both tables by reported protein accession.
    targets = {'P12830':'CDH1','Q9UM11-2':'FZR1'}
    observations = {g:{} for g in targets.values()}
    for name, expected in TABLES.items():
        if checksum(renewal/name)!=expected:
            raise ValueError('Changed human proteomics source')
        with tarfile.open(renewal/name) as archive:
            member, = archive.getmembers()
            counts = member.name.endswith('.csv')
            rows = csv.reader(io.TextIOWrapper(archive.extractfile(member)), delimiter=',' if counts else '\t')
            h = next(rows)
            matches = [r for r in rows if r[h.index('accession' if counts else 'Protein')] in targets]
            if len(matches)!=2 or len({r[h.index('accession' if counts else 'Protein')] for r in matches})!=2:
                raise ValueError('Nonunique or missing human proteomics target')
            for r in matches:
                accession = r[h.index('accession' if counts else 'Protein')]
                record = observations[targets[accession]]
                if counts:
                    record.update(accession=accession, gene=r[h.index('gene')], copies=int(r[h.index('cn')]), peptides=int(r[h.index('peptides')]))
                else:
                    record.update(turnover_gene_field=r[h.index('Gene')], description=r[h.index('Description')],
                                  basal_half_hours=float(r[h.index('half')]), basal_half_fit_error=float(r[h.index('half_err')]),
                                  basal_fit_r2=float(r[h.index('R2')]))
    return dict(mouse_fzr1_rna_hours=half, mouse_accession='NM_019757', mouse_mgi='MGI:1926790',
                source_workbook=dict(symbol=master[0], raw_rna_copies=master[2], rounded_rna_copies=master[4],
                                     protein_copies=master[3], decay_s=master[12], sha256=checksum(MASTER)),
                published_s1=dict(gene=published[0], alias=published[1], stocks_and_half_lives=list(published[3:7]),
                                  mouse_lookup_label=published[11]), sparced_omics=omics, original_cell_cycle_laws=laws,
                human_basal_protein=observations, sha256={**SOURCES,**TABLES})


def forecast(directory, renewal, raw):
    trace = ancestry(directory,renewal)
    prior = json.loads(gzip.decompress((ROOT/'results/flat90_pol2_score.json.gz').read_bytes()))
    regions = windows(raw, {'FZR1':{'accepted_symbols':['FZR1']}})
    region = regions['FZR1']
    if 'exclusion' in region:
        raise ValueError('FZR1 gene-body windows unavailable')
    counts = {k:[] for k in ('early_body','full_body')}
    for i, sample in enumerate(SAMPLES):
        archive, = raw.glob(sample+'*.tar.gz')
        if checksum(archive)!=prior['source_sha256'][sample]:
            raise ValueError('Changed RPB1 library')
        observed, _, total = library(archive,regions)
        if total != prior['library_tags'][i]:
            raise ValueError('Canonical chromosome tag totals disagree')
        for k in counts:
            counts[k].append(observed['FZR1'].get(k))
    half = trace['mouse_fzr1_rna_hours']
    scales = {'library':prior['library_tags'], 'bins':prior['genome_bin_size_factors']}
    sensitivities = []
    for region_name, scale, hours, continuation, omit in product(counts,scales,half,('persist','recover_by_90'),[None,*range(6)]):
        sensitivities.append(dict(region=region_name,scale=scale,half_hours=hours,continuation=continuation,
                                  omitted=None if omit is None else SAMPLES[omit],
                                  log2=donor_component(counts[region_name],scales[scale],hours,continuation,omit)))
    baseline = ROOT/'results/cdh1_fzr1_empirical_forecasts.json'
    empirical = json.loads(baseline.read_bytes())
    return dict(series='E-MTAB-9881', stable_ids=TARGETS, minutes=TIMES, ancestry=trace, donor_region=region,
                donor_library_sha256=prior['source_sha256'], counts=counts, scaling=scales, sensitivities=sensitivities,
                fzr1_log2=donor_component(counts['early_body'],scales['library'],half[-1],'persist',None),
                ramp_log2=projections(empirical['development_24h_fold'],TIMES), prior_ramp_sha256=checksum(baseline),
                protocol_sha256=checksum(PLAN), runner_sha256=checksum(Path(__file__)))


def score(work, runs):
    sealed = json.loads(FREEZE.read_bytes())
    if sealed['protocol_sha256']!=checksum(PLAN) or sealed['runner_sha256']!=checksum(Path(__file__)):
        raise ValueError('Changed prospective comparison')
    counts, tpm, sources = aggregate_transcripts(work,runs)
    scores = {}
    for method,matrix,factors in [('TPM',tpm,median_ratio_factors(list(tpm.values()))),
                                 ('unscaled_TPM',tpm,[1.]*12),('fragments',counts,median_ratio_factors(list(counts.values())))]:
        scores[method] = {}
        for g, stable_id in TARGETS.items():
            variants = guide_contrasts(matrix[stable_id],factors)
            eligible = [g] if min(counts[stable_id])>=10 else []
            arms = {'constant':{g:[0.]*4},'historical_ramp':{g:sealed['ramp_log2'][g]}}
            if g=='FZR1' and sealed['fzr1_log2'] is not None:
                arms['occupancy_turnover'] = {g:sealed['fzr1_log2']}
            scores[method][g] = dict(observed=variants, eligible=bool(eligible), estimated_fragments=counts[stable_id],
                                     accuracy={label:evaluate(arms,{g:curve},eligible,[1,2,3]) for label,curve in variants.items()})
    return dict(freeze_sha256=checksum(FREEZE), source_hashes={r:s['abundance_sha256'] for r,s in sources.items()}, scores=scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    f = sub.add_parser('freeze')
    for name in ('ancestral','renewal','pol2'):
        f.add_argument(name,type=Path)
    s = sub.add_parser('score')
    s.add_argument('work',type=Path)
    s.add_argument('runs',type=Path)
    args = parser.parse_args()
    if args.action=='freeze':
        receipt = forecast(args.ancestral,args.renewal,args.pol2)
        output = FREEZE
    else:
        receipt = score(args.work,args.runs)
        output = ROOT/'results/fzr1_carrera_transfer.json'
    payload = json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if output.exists() and output.read_text()!=payload:
        raise ValueError('Existing result does not reproduce')
    if not output.exists():
        with output.open('x') as stream:
            stream.write(payload)
