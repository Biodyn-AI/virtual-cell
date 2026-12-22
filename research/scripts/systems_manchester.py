"""Reproduce the historical guide-balanced Carrera RNA endpoint on the 600 roster."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from scripts import review_carrera_rna as historical
from scripts.score_dusp6_gse282654 import median_ratio_factors

REPO = Path(__file__).resolve().parents[1]
PLAN = 'eda847757e5c60cd6bc36c5bbe2adf5d84e9a8db72783cd314837e2d1a5de28a'
RUNS = [f'ERR{i}' for i in range(4970268,4970280)]
TIMES = [0,30,90,180]
TITLES = [f'NT1_{t:03d}min_rep{r}' for t in TIMES for r in (1,2)]+[f'NT2_{t:03d}min_rep1' for t in TIMES]
VIEWS = ('y','y_finite','y_counts','y_nt1','y_nt2','y_unscaled')
FILES = ('docs/systems_manchester_plan.md','scripts/systems_manchester.py',
         'tests/test_systems_manchester.py','scripts/review_carrera_rna.py',
         'scripts/score_dusp6_gse282654.py')
PINS = {
    'ena_samples.tsv':'59e79924d9c8064af68763f77ded495c390b486fdac8542e940b5e6437a3ad72',
    'whole-libraries/gene-matrix-manifest.json':'f1d761b7d62762bf668bfaf8c0506ba487f7841d72d32383811e3423e44af050',
    'whole-libraries/index.json':'552e051a360337e03c7f53b1026dc1ac6626e67a40f3b192e990bb17459b65c7',
    'whole-libraries/transcript-genes.tsv':'576bdc812f1774b930dd4f0f682f4465a6f1798deb09838db799e50c8a123026',
}
TABLES = {
    'estimated_fragment_counts.tsv.gz':'d4c54a6ad1762017240af7358ae090a4bc3083f49ddc2a22de9b6ada1d8af1ed',
    'transcript_summed_TPM.tsv.gz':'e78969d1945651ff763746e3bf84cbd3d81b114d1ed0d59fbd7dd06b5a321783',
}
ANNOTATION = {
    'cell/issued/kinetics.csv':'0629f917f0218f5d69baaf0a6bcfee2db50498ae99d846bac8710dd380cf6447',
    'egf-reference/design.json':'6c34f214734a265c83ee7631abd9c297c64260e2b078bda6443d8120d0255b8b',
    'egf-reference/mapping.json.gz':'4c2c4ac2d351c8854fdc0efccdb05d44b93debf605d67546f489547f50968e12',
}
ISSUES = {
    'transfer/Kiselev':'30bf41d2034b06d1c53591abfc1239d2c459925fc0a13cb025fe7a79ccd6179c',
    'transfer/Weizmann':'f425966ff6f3a978c12eb534a11cb151bb83c4ccfff3dbd290359d99eec9d7c5',
    'observer/Kiselev':'5dd3e41b31809c4e5431847897255e5bd200f7a2539c9b37f3c6dc9c43dde2be',
    'observer/Weizmann':'8183b03143b7f322d24f4750f83fa349ff0d6b4c3bb058bdcf893495d43f692e',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_labels(manifest, samples):
    if (manifest['study']!='E-MTAB-9881' or manifest['accessions']!=RUNS or manifest['titles']!=TITLES
            or manifest['genes']!=61583 or manifest['table_sha256']!=TABLES
            or manifest['index_metadata_sha256']!=PINS['whole-libraries/index.json']
            or set(manifest['library_abundance_sha256'])!=set(RUNS)
            or samples!=dict(zip(RUNS,TITLES)) or RUNS!=historical.RUNS or TITLES!=historical.TITLES):
        raise ValueError('Different source library or identity')


def align(genes, by_id, annotation):
    reverse = {name:key for key,name in by_id.items()}
    if (len(by_id)!=len(reverse) or len(set(genes))!=len(genes) or not set(genes)<=reverse.keys()
            or any(reverse[g] not in annotation for g in genes)):
        raise ValueError('Missing or ambiguous annotation')
    return [reverse[g] for g in genes]


def registration(source, analyses):
    """Only annotations, accessions, frozen inventories and symbol axes are used here."""
    code = {name:digest(REPO/name) for name in FILES}
    if (code[FILES[0]]!=PLAN or code[FILES[3]]!='62aaf1783afb051cd962f8bcd91c545854a8bb77b4c1b7db6cc8c66e2140aecd'
            or code[FILES[4]]!='14fe31ed40c275cce59dfe2b2334d6fd4348a28cebcdac225ccbc75afc1c0b0b'):
        raise ValueError('Design or historical helper changed')
    if any(digest(source/p)!=pin for p,pin in PINS.items()):
        raise ValueError('Different metadata')
    work = source/'whole-libraries'
    with (source/'ena_samples.tsv').open() as stream:
        samples = list(csv.DictReader(stream,delimiter='\t'))
    if len(samples)!=12 or len({row['sample_accession'] for row in samples})!=12:
        raise ValueError('Wrong sample count')
    manifest = json.loads((work/'gene-matrix-manifest.json').read_text())
    check_labels(manifest,{r['run_accession']:r['sample_title'] for r in samples})
    index = json.loads((work/'index.json').read_text())
    with (work/'transcript-genes.tsv').open() as stream:
        mapping = dict(csv.reader(stream,delimiter='\t'))
    universe = set(mapping.values())
    if (index['ensembl_release']!=109 or len(mapping)!=index['transcript_count']
            or len(universe)!=index['gene_count'] or len(universe)!=manifest['genes']
            or index['mapping_sha256']!=PINS['whole-libraries/transcript-genes.tsv']):
        raise ValueError('Inconsistent annotation release')

    def system(name):
        return analyses/('2026-12-18-systems-'+name)

    if any(digest(system(name))!=pin for name,pin in ANNOTATION.items()):
        raise ValueError('Changed gene roster')
    designs = json.loads(system('egf-reference/design.json').read_text())
    with gzip.open(system('egf-reference/mapping.json.gz'),'rt') as stream:
        by_id = json.load(stream)['GSE69822']
    with system('cell/issued/kinetics.csv').open() as stream:
        modeled = {row['gene'] for row in csv.DictReader(stream)}
    genes = sorted(modeled.intersection(*(d['genes'] for d in designs.values())))
    if len(genes)!=5618 or len(modeled)!=6486:
        raise ValueError('Incorrect common panel size')
    ids = align(genes,by_id,universe)
    for name,pin in ISSUES.items():
        path = system(name)
        if digest(path/'issued.json')!=pin:
            raise ValueError('Wrong frozen axis receipt')
        outputs = json.loads((path/'issued.json').read_text())['outputs']
        for key,expected in outputs.items():
            packet = path/(key+'.npz')
            if digest(packet)!=expected:
                raise ValueError('Modified axis source')
            # NPZ loads only the named uncompressed member. No predictions are deserialized.
            with np.load(packet,allow_pickle=False) as archive:
                if not np.array_equal(archive['genes'],genes):
                    raise ValueError('Different gene order')
    return dict(series='E-MTAB-9881',program='Manchester',genes=genes,ensembl=ids,minutes=TIMES[1:],
                code=code,annotations=ANNOTATION,source=PINS,table_hashes=TABLES,axes=ISSUES),universe


def read_matrix(path, pin):
    if digest(path)!=pin:
        raise ValueError('Measurement checksum mismatch')
    return historical.load_matrix(path)


def scales(matrix):
    # Reuse the scalar natural-log / fsum implementation of the original stock assay.
    return np.asarray(median_ratio_factors(matrix.tolist()))


def curves(tpm, counts, rows):
    if (tpm.shape!=counts.shape or tpm.ndim!=2 or tpm.shape[1]!=12 or len(set(rows))!=len(rows)
            or np.any(rows<0) or np.any(rows>=len(tpm))):
        raise ValueError('Inconsistent measurement layout')
    primary = historical.design_contrasts(tpm[rows],scales(tpm))
    fragments = historical.design_contrasts(counts[rows],scales(counts))
    unscaled = historical.design_contrasts(tpm[rows],np.ones(12))
    balanced = primary['guide_balanced']
    threshold = (counts[rows]>=10).all(axis=1)
    views = (balanced,balanced,fragments['guide_balanced'],primary['NT1'],primary['NT2'],
             unscaled['guide_balanced'])
    packet = {}
    for key,view in zip(VIEWS,views,strict=True):
        valid = np.isfinite(view[:,1:]).all(axis=1)
        if key!='y_finite':
            valid &= threshold
        packet[key] = np.where(valid[:,None],view[:,1:],np.nan)
    return packet


def run(stage, folder, source, analyses):
    record,universe = registration(source,analyses)
    roster = folder/'registration.json'
    if stage=='register':
        with roster.open('x') as out:
            json.dump(record,out,indent=2,allow_nan=False)
        print('Registered genes',len(record['genes']),digest(roster))
        return
    if stage!='extract' or record!=json.loads(roster.read_text()):
        raise ValueError('Enrollment must precede extraction without changes')
    work = source/'whole-libraries'
    matrices = [read_matrix(work/k,pin) for k,pin in TABLES.items()]
    (names,counts),(tpm_ids,tpm) = matrices
    if names!=tpm_ids or set(names)!=universe:
        raise ValueError('Mismatched or missing transcriptome rows')
    index = {name:i for i,name in enumerate(names)}
    rows = np.array([index[key] for key in record['ensembl']])
    values = curves(tpm,counts,rows)
    destination = folder/'score_only'
    destination.mkdir()
    path = destination/'E-MTAB-9881.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,genes=np.array(record['genes']),minutes=np.array(TIMES[1:],dtype=np.int64),
                            **values)
    with np.load(path,allow_pickle=False) as archive:
        for name,expected in values.items():
            if not np.array_equal(archive[name],expected,equal_nan=True):
                raise ArithmeticError('Archive differs from calculation')
    qc = dict(rows=len(names),panel=len(rows),passing_fragments=int((counts[rows]>=10).all(axis=1).sum()),
              complete_genes={k:int(np.isfinite(v).all(axis=1).sum()) for k,v in values.items()},
              registration=digest(roster),packet=digest(path),python=platform.python_version(),
              numpy=np.__version__)
    with (destination/'qc.json').open('x') as f:
        json.dump(qc,f,indent=2)
    print(qc)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','extract'))
    for argument in ('folder','source','analyses'):
        parser.add_argument(argument,type=Path)
    run(**vars(parser.parse_args()))
