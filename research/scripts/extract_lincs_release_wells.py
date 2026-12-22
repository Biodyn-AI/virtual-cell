"""Recover matched physical LINCS wells from the Broad 2020 Level 3 reprocessing."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from extract_lincs_level3_wells import FREEZE, ROOT

MATRIX_URL = ('https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level3/'
              'level3_beta_all_n3026460x12328.gctx?versionId=MiBZzn7qIMc6TOYVTv.70HuBUppPaTSY')
MATRIX_BYTES = 119058301595
MATRIX_ETAG = '705252ea52c52be4156040bb32243431-7570'


def registered_positions(ids, wanted, block=100000):
    positions = {}
    encoded = {key.encode(): key for key in wanted}
    for start in range(0, len(ids), block):
        for offset, raw in enumerate(ids[start:start+block]):
            if raw in encoded:
                key = encoded[raw]
                if key in positions:
                    raise ValueError('Duplicate matrix coordinate for ' + key)
                positions[key] = start + offset
    return positions


def grouped_positions(positions, chunk_size):
    groups = {}
    for key, index in positions.items():
        start = index // chunk_size * chunk_size
        groups.setdefault(start, []).append((key, index - start))
    return groups


def chunk_values(matrix, wells, genes, shape):
    sample_chunk, gene_chunk = shape
    values = {gene: {} for gene in genes}
    sample_groups = grouped_positions(wells, sample_chunk)
    gene_groups = grouped_positions(genes, gene_chunk)
    for sample_start, sample_offsets in sample_groups.items():
        for gene_start, gene_offsets in gene_groups.items():
            # Each compressed chunk is fetched once even when many requested wells share it.
            chunk = matrix[sample_start:sample_start+sample_chunk, gene_start:gene_start+gene_chunk]
            for well, sample_offset in sample_offsets:
                for gene, gene_offset in gene_offsets:
                    intensity = float(chunk[sample_offset, gene_offset])
                    if not math.isfinite(intensity) or intensity == -666:
                        raise ValueError('Missing abundance for ' + well + ' and ' + gene)
                    values[gene][well] = intensity
    return values


def confirm_conditions(plates, entries):
    for plate, design in plates.items():
        samples = {well: float(dose) for dose, well in design['drug'].items()}
        samples.update({well: None for well in design['DMSO']})
        for well, dose in samples.items():
            if well not in entries:
                continue
            row = entries[well]
            drug = dose is not None
            valid = (row['sample_id'] == well == row['det_plate'] + ':' + row['det_well']
                     and row['cell_iname'] == 'MCF10A' and row['det_plate'] == plate
                     and row['pert_time_unit'] == 'h' and float(row['pert_time']) == design['hours'])
            if drug:
                valid = (valid and row['pert_type'] == 'trt_cp' and row['cmap_name'].lower() == 'gefitinib'
                         and row['pert_id'] == 'BRD-K64052750' and row['pert_dose_unit'] == 'uM'
                         and float(row['pert_dose']) == dose)
            else:
                valid = valid and row['pert_type'] == 'ctl_vehicle' and row['cmap_name'].lower() == 'dmso'
            if not valid:
                raise ValueError('Physical or experimental conditions differ at ' + well)


def extract(directory):
    import fsspec
    import h5py

    frozen = (ROOT / 'results/lincs_gefitinib_dose_forecast.json.gz').read_bytes()
    if sha256(frozen).hexdigest() != FREEZE:
        raise ValueError('Unexpected prediction freeze')
    design = json.loads(gzip.decompress(frozen))
    targets = {gene: symbol for symbol, gene in design['gene_to_entrez'].items()}
    wells = {well for plate in design['plates'].values() for well in plate['DMSO']+list(plate['drug'].values())}
    geneinfo = json.loads((directory/'geneinfo_beta_registered.json').read_text())
    samples = json.loads((directory/'instinfo_beta_registered.json').read_text())
    if set(geneinfo['kept']) != set(targets) or not set(samples['kept']) <= wells:
        raise ValueError('Wrong release metadata targets')
    for gene, row in geneinfo['kept'].items():
        if row['gene_id'] != gene or row['gene_symbol'] != targets[gene] or row['feature_space'] != 'landmark':
            raise ValueError('Target is not the registered measured landmark ' + gene)
    confirm_conditions(design['plates'], samples['kept'])
    with fsspec.open(MATRIX_URL, 'rb', block_size=262144) as remote, h5py.File(remote, 'r') as source:
        matrix = source['/0/DATA/0/matrix']
        if remote.size != MATRIX_BYTES or matrix.shape != (3026460, 12328) or matrix.chunks != (262, 1000):
            raise ValueError('Different release matrix')
        genes = registered_positions(source['/0/META/ROW/id'], targets)
        columns = registered_positions(source['/0/META/COL/id'], wells)
        if genes.keys() != targets.keys() or columns.keys() != samples['kept'].keys():
            raise ValueError('Source phenotype metadata and exact matrix identities differ')
        values = chunk_values(matrix, columns, genes, matrix.chunks)
    return dict(genes=values, sources=dict(release='Broad LINCS2020 Level 3', url=MATRIX_URL,
                matrix_etag=MATRIX_ETAG, matrix_bytes=MATRIX_BYTES, forecast_sha256=FREEZE,
                geneinfo=geneinfo, instinfo=samples, row_positions=genes, column_positions=columns,
                missing_registered_wells=sorted(wells-columns.keys())))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    report = extract(args.directory)
    packed = gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False, separators=(',', ':')).encode(), mtime=0)
    if args.output.exists() and args.output.read_bytes() != packed:
        raise ValueError('Different release readback already saved')
    args.output.write_bytes(packed)
    print(len(report['genes']), 'genes and', len(report['sources']['column_positions']), 'wells', sha256(packed).hexdigest())
