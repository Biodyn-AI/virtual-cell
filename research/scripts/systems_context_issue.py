"""Issue basal-context forecasts from pinned metadata, public priors and 594 clocks only."""
import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import tarfile
import time

import numpy as np
import scipy

from vhcell.systems_adaptation import compile_network
from vhcell.systems_cell import CLOCKS
from vhcell.systems_context import MODES, abundance, contextualize, simulate, translate_table
from vhcell.systems_regulation import Evidence, consensus_edges

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'docs/systems_context_plan.md':'d5e1ebbe21943e487bd88f7a152d8b00a2e13e3f8d0a014a682d81cc430430b0',
    'src/vhcell/systems_adaptation.py':'e764521993d4c8f90b43ad44636e362f9d9d98a86000448b2427511fb0acbbd6',
    'src/vhcell/systems_cell.py':'e790d6a5d68f76a1ef9acecab3dd7d0ccca8b6015c7026e1e21fb14e3af54821',
    'src/vhcell/systems_regulation.py':'34ef76228c7c83e85f096035f4efb77067bd52a1d47d6cec2dde20134bdd0dc7',
}
FILES = ('src/vhcell/systems_context.py','scripts/systems_context_issue.py',
         'tests/test_systems_context.py','tests/test_systems_context_issue.py')
GEO = 'series/GSE126nnn/GSE126736/soft/GSE126736_family.soft.gz'
SAMPLES = 'samples/GSM3611nnn/'
RNA = SAMPLES+'GSM3611934/suppl/GSM3611934_MCF10A_FS_RNA_gene.csv.gz'
RPF = SAMPLES+'GSM3611932/suppl/GSM3611932_MCF10A_FS_RPF_gene.csv.gz'
ACCESSIONS = {
    GEO:'a86ab21ed8a1fc903551389d6773feaae122543da7721395e6a152677767d715',
    RNA:'e23867bdfe0c02e00793268e46b262863795ee21635ff7a949581f6997bce2a7',
    RPF:'ab8d2e8b91f0873a3e04c59b5c134ee190e6c39c22e3ec8900ac7d22bcd1287e',
}
RULER = 'sources/wellcomeopenres-3-15665-s0005.tgz'
SOURCES = {
    'issued/issued.json':'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3',
    'issued/kinetics.csv':'0629f917f0218f5d69baaf0a6bcfee2db50498ae99d846bac8710dd380cf6447',
    'issued/drivers.json':'4b6d38dcf88065b3f4672bfb9612fe749c1074410dcf684741cfcbceb57cb005',
    'sources/hgnc_complete_set.txt':'40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea',
    'sources/signaling.tsv':'c7e7d6f9aecdc3e96e30ba379699600417ec41fd537a870b3019072b3b829066',
    'sources/collectri.tsv':'e792a2ba10765f7fcd0c518c6200c1d91ad73676dadb07252247a7d9dd0e384c',
    RULER:'46295b02efc65eef37a53064ea870d6cbb156fede90a3b20d87b5b9c1dfeac76',
}
CHECK = {
    'issued.json':'2df770f3efa7bbd663e5a5f8f2505994778244fa6400d16185022e2c53ce24ad',
    'full.npz':'14d3b1de6988674c50b50a115f9e8c544689d52fca97fbe9be391ea93b07d4f2',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def authenticate(folder, pins):
    for name,pin in pins.items():
        if digest(folder/name) != pin:
            raise ValueError(f'Incorrect source {name}')


def confirm_growth(path):
    titles, lines = {}, set()
    with gzip.open(path,'rt') as f:
        sample = None
        for line in f:
            if line.startswith('^SAMPLE = '):
                sample = line.strip().split()[-1]
            if sample in ('GSM3611932','GSM3611934'):
                if line.startswith('!Sample_title = '):
                    titles[sample] = line.partition(' = ')[2].strip()
                if line.strip() == '!Sample_characteristics_ch1 = cell line/type: MCF10A':
                    lines.add(sample)
    if titles != {'GSM3611932':'MCF10A Full Serum ribosome protected fragments',
                  'GSM3611934':'MCF10A Full Serum RNA-seq'} or set(titles) != lines:
        raise ValueError('Wrong cell line or treatment')


def read_gene_table(path, kind, expected=19055):
    with gzip.open(path,'rt') as f:
        stream = csv.reader(f)
        field = 'MCF10A.FS.RPKM.'+{'RNA':'RNA','RPF':'Ing'}[kind]
        if next(stream)[1:4] != ['ENSEMBL.Gene.ID','Name.x',field]:
            raise ValueError('Invalid gene-table header')
        rows = [(key,g,v) for _,key,g,v,_,_ in stream]
    if len(rows) != expected:
        raise ValueError('Incomplete gene table')
    return rows


def read_context(prior, ncbi, catalog, nodes):
    confirm_growth(ncbi/GEO)
    with tarfile.open(prior/RULER) as package:
        member, = package.getmembers()
        if not member.isfile() or member.size != 766024:
            raise ValueError('Wrong basal table')
        with io.TextIOWrapper(package.extractfile(member)) as f:
            protein = [(r['accession'],r['gene'],r['cn']) for r in csv.DictReader(f)]
    if len(protein) != 12233:
        raise ValueError('Truncated protein table')
    records = [read_gene_table(ncbi/RNA,'RNA'),read_gene_table(ncbi/RPF,'RPF'),protein]
    tables = [translate_table(rows,catalog,i==2) for i,rows in enumerate(records)]
    features = np.array([[v.get(name,np.nan) for v in tables] for name in nodes])
    coverage = {label:dict(rows=len(records[j]), mapped=len(v), zeros=int(sum(x==0 for x in v.values())),
                           nodes=int(np.isfinite(features[:,j]).sum()))
                for j,(label,v) in enumerate(zip(('rna','footprint','protein'),tables,strict=True))}
    return features,coverage


def read_network(prior):
    with (prior/'sources/hgnc_complete_set.txt').open() as f:
        catalog = {r['symbol']:(r['ensembl_gene_id'],set(r['uniprot_ids'].split('|'))-{''})
                   for r in csv.DictReader(f,delimiter='\t')
                   if r['locus_group']=='protein-coding gene' and r['status']=='Approved'}
    edges = []
    for layer in ('signaling','collectri'):
        with (prior/'sources'/(layer+'.tsv')).open() as f:
            edges.append(consensus_edges(csv.DictReader(f,delimiter='\t'),catalog,layer=='collectri'))
    with (prior/'issued/kinetics.csv').open() as f:
        clocks = list(csv.DictReader(f))
    evidence = Evidence(catalog,*edges,{}, {}, {}, {})
    net = compile_network(evidence)
    np.testing.assert_array_equal(net.genes,[r['gene'] for r in clocks])
    def clock(key):
        return np.array([float(r[key]) for r in clocks])
    net = replace(net, delay=clock('delay_min'), rna_half=clock('rna_half_min'),
                  protein_half=clock('protein_half_min'))
    driver = np.array(json.loads((prior/'issued/drivers.json').read_bytes())['tight'])
    return catalog,net,driver


def summarize(values,reference):
    return dict(changed=int((np.max(abs(values),axis=0)>.001).sum()),max_abs=float(abs(values).max()),
                max_delta=float(abs(values-reference).max()),mean_by_minute=values.mean(axis=1).tolist())


def gap(first,second):
    return {k:float(np.max(abs(first[k]-second[k]))) for k in ('rna','protein')}


def issue(prior,ncbi,reference,output):
    started = time.monotonic()
    code = PINS | {k:digest(ROOT/k) for k in FILES}
    inputs = [(ROOT,code),(prior,SOURCES),(ncbi,ACCESSIONS),(reference,CHECK)]
    for directory,pins in inputs:
        authenticate(directory,pins)
    catalog,net,driver = read_network(prior)
    context,coverage = read_context(prior,ncbi,catalog,net.nodes)
    votes = np.isfinite(context).sum(1)
    weights = abundance(context,'full')
    regulators = net.transcription.getnnz(axis=0)>0
    counts = dict(genes=len(net.genes),nodes=len(net.nodes),regulators=int(regulators.sum()),
                  regulator_support=np.bincount(votes[regulators],minlength=4).tolist(),
                  node_support=np.bincount(votes,minlength=4).tolist(),zero_nodes=int((weights==0).sum()),
                  signaling_edges=net.signal.nnz,transcription_edges=net.transcription.nnz)
    print('Coverage',counts,coverage,flush=True)
    # Verify the original linear limit without adding that estimate to the rival pool.
    with np.load(reference/'full.npz') as baseline:
        np.testing.assert_array_equal(baseline['genes'],net.genes)
        np.testing.assert_array_equal(baseline['minutes'],CLOCKS)
        agreement = gap(simulate(net,CLOCKS,driver,'linear_context'),baseline)
    if max(agreement.values()) > 1.e-10:
        raise ArithmeticError('Neutral linear model differs from 601')
    print('Linear limit',agreement,flush=True)
    output.mkdir(exist_ok=False)
    files,summary,routes = {},{},{}
    for mode in MODES:
        changed = contextualize(net,context,mode)
        routes[mode] = dict(recurrent_bound=changed.max_recurrent,signal_bound=changed.max_signal,
                            transcription_bound=changed.max_transcription,
                            changed_signaling=(changed.signal-net.signal).nnz,
                            changed_transcription=(changed.transcription-net.transcription).nnz,
                            signaling_edges=changed.signal.nnz,transcription_edges=changed.transcription.nnz)
        curves = simulate(changed,CLOCKS,driver,mode)
        np.testing.assert_array_equal(curves['genes'],net.genes)
        np.testing.assert_array_equal(curves['minutes'],CLOCKS)
        if mode=='full':
            full = curves
            reverse = simulate(changed,CLOCKS,driver*[1,-1,-1],mode)
            reversal = gap(full,{k:-reverse[k] for k in ('rna','protein')})
            if max(reversal.values())>1.e-10:
                raise ArithmeticError('Reversal failed')
        if mode=='zero':
            for key in ('rna','protein'):
                np.testing.assert_array_equal(curves[key],0.)
        summary[mode] = {k:summarize(curves[k],full[k]) for k in ('rna','protein')}
        path = output/(mode+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,**curves)
        files[path.name] = digest(path)
        with np.load(path,allow_pickle=False) as saved:
            for k,value in curves.items():
                np.testing.assert_array_equal(saved[k],value)
        print(mode,round(time.monotonic()-started,2),files[path.name],flush=True)
    for directory,pins in inputs+[(output,files)]:
        authenticate(directory,pins)
    report = dict(study=606,sources=SOURCES,ncbi=ACCESSIONS,verification_only=CHECK,code=code,
                  counts=counts,coverage=coverage,minutes=CLOCKS,limits=routes,
                  neutral_linear_gap=agreement,reversal_gap=reversal,modes=summary,files=files,
                  python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__)
    with (output/'issued.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('Issued',digest(output/'issued.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('prior','ncbi','reference','output'):
        parser.add_argument(key,type=Path)
    issue(**vars(parser.parse_args()))
