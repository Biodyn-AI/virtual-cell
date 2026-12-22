"""Compare the model's starting protein stocks and fractional synthesis to basal Src-ER measurements."""
import argparse
import csv
from hashlib import sha256
import io
import json
from math import isclose, log, isfinite
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

from audit_myc_protein_turnover import TABLES, AVOGADRO, TABLE_DIR
from fit_erk_rna_response import ROOT, background
from run_ieg_translation_demand import audit_laws, REACTIONS
from simulate_ieg_translation_metabolism import EXTRA_REACTIONS, extra_chain_references
from vhcell.ieg_protein import read_observables, protein_observers
from vhcell.protein_renewal import source_birth
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

IDS = {'MYC':'P01106','ATR':'Q13535','EIF4EBP1':'Q13541','GRB2':'P62993'}


TRANSFORMED_TABLE = 'wellcomeopenres-3-15665-s0009.tgz'
TRANSFORMED_SHA = 'de6bbd059b4cce2890609599ec9eca359ebbff5167f5db995a03594410871b76'


def compare_blocks(dual, transformed):
    """Test the reported half-time itself, independently of row order or incidental fit fields."""
    single = dict(transformed)
    if len(single)!=len(transformed) or len({p for p,_,_ in dual})!=len(dual) or set(single)!={p for p,_,_ in dual}:
        raise ValueError('Expected identical unique accession sets across published tables')
    a=sum(x==single[p] for p,x,_ in dual)
    b=sum(y==single[p] for p,_,y in dual)
    if b!=len(dual) or a==b:
        raise ValueError('Transformed half-times do not uniquely reproduce the second block')
    return dict(matched_accessions=len(dual), A_exact=a,B_exact=b)


def extract(directory):
    output = {g:{} for g in IDS}
    dual = []
    for name,digest in TABLES.items():
        body = (directory/name).read_bytes()
        if sha256(body).hexdigest()!=digest:
            raise ValueError('Published pulse-SILAC supplement changed')
        with tarfile.open(fileobj=io.BytesIO(body)) as archive:
            member, = archive.getmembers()
            counts = member.name.endswith('.csv')
            stream = csv.reader(io.TextIOWrapper(archive.extractfile(member)),delimiter=',' if counts else '\t')
            header = next(stream)
            if not counts:
                starts = [i for i,v in enumerate(header) if v=='id']
                if len(starts)!=2 or header[starts[0]:starts[1]]!=header[starts[1]:]:
                    raise ValueError('Unexpected two-block basal fits table')
            for row in stream:
                if not counts:
                    half = header.index('half')-starts[0]
                    dual.append((row[0],float(row[starts[0]+half]),float(row[starts[1]+half])))
                gene = row[header.index('gene' if counts else 'Gene')]
                if gene not in IDS:
                    continue
                accession = row[header.index('accession' if counts else 'Protein')]
                expected = 'Q13535-2' if gene=='ATR' else IDS[gene]
                if accession!=expected:
                    raise ValueError(f'Unrecognized accession for {gene}')
                record = output[gene]
                label = 'copies_per_cell' if counts else 'fit_blocks'
                if label in record:
                    raise ValueError(f'Ambiguous accession for {gene}')
                record.update(reported_accession=accession,source_gene=gene,gene_accession_matches=accession==IDS[gene])
                if counts:
                    record.update(copies_per_cell=int(row[header.index('cn')]),peptides=int(row[header.index('peptides')]))
                else:
                    record[label] = {}
                    for n,start in enumerate(starts):
                        block = dict(zip(header[starts[1]:],row[start:start+len(header[starts[1]:])],strict=True))
                        v = {k:float(block[k]) for k in ('turn','half','half_err','tau','tau_err','offset','R2')}
                        v['usable_time_scale'] = (record['gene_accession_matches'] and all(isfinite(x) for x in v.values())
                            and v['half']>0 and v['half_err']>0 and 0<v['tau']<=72 and 0<v['tau_err']<12
                            and v['offset']>0 and isclose(v['half'],v['tau']*log(2),rel_tol=2e-5))
                        record[label]['AB'[n]] = v
    if any(set(r.get('fit_blocks',{}))!={'A','B'} or r.get('copies_per_cell',0)<=0 for r in output.values()):
        raise ValueError('Incomplete reference table for selected proteins')
    body = (directory/TRANSFORMED_TABLE).read_bytes()
    if sha256(body).hexdigest()!=TRANSFORMED_SHA:
        raise ValueError('Transformed pulse-SILAC table changed')
    with tarfile.open(fileobj=io.BytesIO(body)) as archive:
        member, = archive.getmembers()
        stream = csv.DictReader(io.TextIOWrapper(archive.extractfile(member)),delimiter='\t')
        single = [(r['Protein'],float(r['half'])) for r in stream]
    return output,compare_blocks(dual,single)


def measure(tables, fastas):
    references,comparison = extract(tables)
    mane = extra_chain_references()
    ledger = json.loads((ROOT/'results/myc_only_translation_demand.json').read_bytes())
    mane['MYC'] = ledger['references']['MYC']['P01106-2']
    seqs = {}
    for g in IDS:
        accession=references[g]['reported_accession']
        for a in dict.fromkeys([IDS[g],accession]):
            raw = (fastas/(a+'.fasta')).read_bytes()
            head,*lines=raw.decode().splitlines()
            chain=''.join(lines)
            if not head.startswith('>sp|'+a+'|') or ' GN='+g+' ' not in head+' ':
                raise ValueError('Unexpected UniProt record for '+a)
            seqs[a]=dict(fasta_sha256=sha256(raw).hexdigest(),residues=len(chain),
                         sequence_sha256=sha256(chain.encode()).hexdigest())
        exact = seqs[accession]['sequence_sha256']==mane[g]['sequence_sha256']
        references[g]['reported_accession_matches_funded_MANE_chain']=exact
        for block in references[g]['fit_blocks'].values():
            block['usable_time_scale'] = block['usable_time_scale'] and exact
    if seqs['Q13535']['sequence_sha256']!=mane['ATR']['sequence_sha256'] or references['ATR']['reported_accession_matches_funded_MANE_chain']:
        raise ValueError('Changed ATR isoform identity')
    model,identity=build_research_profile(background(),'flat90',ROOT/'results')
    rhs=ConcentrationRHS(model,dict.fromkeys(LIGANDS,0.))
    laws=audit_laws(model,{g:({**REACTIONS,**EXTRA_REACTIONS})[g] for g in IDS})
    births=source_birth(rhs.initial_state,rhs.species,laws)
    xml=ET.fromstring(model)
    volumes={e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    locations={e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    pools=protein_observers(read_observables(ROOT/'data/sparced/input_files/Observables.txt'),','.join(IDS),
                            rhs.species,locations,volumes)
    derivatives=rhs(0.,rhs.initial_state)
    for g,terms in pools.items():
        stock=sum(rhs.initial_state[i]*w for i,w in terms)
        net=sum(derivatives[i]*w for i,w in terms)
        references[g]['model']=dict(copies_at_initial=stock*1e-9*AVOGADRO,copies_produced_per_second=births[g]*1e-9*AVOGADRO,
                                    net_stock_rate_fraction_per_hour=3600*net/stock,
                                    basal_replacement_half_hours=log(2.)*stock/births[g]/3600.)
    return dict(proteins=references,half_column_comparison=comparison,source_sha256={**TABLES,TRANSFORMED_TABLE:TRANSFORMED_SHA},sequence_records=seqs,profile_sha256=identity['sbml_sha256'],
                scope='Conditional replacement times in basal MCF10A Src-ER. The second half column reproduces the transformed supplement. The first column is attributed to basal cells by table caption, complement and published SERPINB4 pattern. Apparent renewal does not isolate physical loss.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,default=TABLE_DIR)
    parser.add_argument('--fastas',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    receipt=measure(args.tables,args.fastas)
    with args.output.open('x') as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False)
        stream.write('\n')
