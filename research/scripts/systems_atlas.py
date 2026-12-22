"""Assemble the historical human gene atlas using only annotations and baseline priors."""
import argparse
import csv
import gzip
from hashlib import file_digest
import io
import json
from pathlib import Path
import platform
import re
import tarfile
import zipfile

import numpy as np
import scipy
from scipy import sparse
from scipy.stats import rankdata

from scripts.systems_cell_issue import SOURCES, NATIVE
from scripts.systems_context_issue import ACCESSIONS, GEO, RNA, RPF, RULER, confirm_growth, read_gene_table
from vhcell.systems_atlas import (basal_values, binary, hierarchy, peer_mean, reaction_bindings,
                                 representatives, shuffled, signed, unique_index)
from vhcell.systems_context import translate_table
from vhcell.systems_metabolic import load_model, PINS
from vhcell.systems_regulation import load_evidence


ROOT=Path(__file__).resolve().parents[1]
CHASE='results/human_mature_rna_chase_fit.json.gz'
PINNED={
    'docs/systems_atlas_plan.md':'0ae1d60fbcbfa13f4e1718404f32df1ec445d355734e3174f15b7562cb86dd72',
    'scripts/systems_cell_issue.py':'5ad53ffb27579cebbfb429697ed12ec18904668d067a8faf94c29cf411f2d28d',
    'scripts/systems_context_issue.py':'de84c60cd1166443dd0916ab5fcb91df3164d94bd74c8116544c4468a3e210fc',
    'src/vhcell/systems_regulation.py':'34ef76228c7c83e85f096035f4efb77067bd52a1d47d6cec2dde20134bdd0dc7',
    'src/vhcell/systems_cell.py':'e790d6a5d68f76a1ef9acecab3dd7d0ccca8b6015c7026e1e21fb14e3af54821',
    'src/vhcell/systems_context.py':'69828fe175310d1706d327f793b7377cdca701453d4d7c95c35d12dcaef0df6e',
    'src/vhcell/systems_adaptation.py':'e764521993d4c8f90b43ad44636e362f9d9d98a86000448b2427511fb0acbbd6',
    'src/vhcell/systems_metabolic.py':'c46a3d6f9622ea21c167a4be3dc67a7b14e7da760eb5305f2c8e5782fc10de5e',
    CHASE:NATIVE[Path(CHASE).name],
}
FILES=['scripts/systems_atlas.py','src/vhcell/systems_atlas.py',
       'tests/test_systems_atlas.py','tests/test_systems_atlas_issue.py']
PUBLIC='63caab7db64ee711fba72f09c08b789c943058f308c0648b916bdff1b030909b'


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def authenticate(inputs):
    for path,pin in inputs.items():
        if digest(path)!=pin:
            raise ValueError(f'Unexpected file {path.name}')


def chromosome(location):
    if location in ('mitochondria','not on reference assembly'):
        return 'MT' if location=='mitochondria' else 'unplaced'
    match=re.match(r'^(1[0-9]|2[0-2]|[1-9]|X|Y)(?=$|p|q|cen| )',location)
    if not match:
        raise ValueError('Unknown cytogenetic location')
    return match[1]


def compare_original(meta,rows):
    mask=meta['modeled']
    if meta['genes'][mask].tolist()!=[r['gene'] for r in rows]:
        raise ValueError('Prior genes changed')
    for key,default,flag in [('delay_min',10.,'span_known'),('rna_half_min',240.,'rna_measured'),
                             ('protein_half_min',1440.,'protein_measured')]:
        values=meta[key][mask]
        if (not np.array_equal(np.nan_to_num(values,nan=default),[float(r[key]) for r in rows])
                or any(str(ok)!=r[flag] for ok,r in zip(np.isfinite(values),rows))):
            raise ValueError('Clock or support mismatch')
    demand=np.nan_to_num(meta['demand'][mask])
    if not np.array_equal(demand/demand.sum(),[float(r['mass_fraction']) for r in rows]):
        raise ValueError('Demand proxy mismatch')


def coding_axis(prior):
    with (prior/'sources/hgnc_complete_set.txt').open() as f:
        rows=[r for r in csv.DictReader(f,delimiter='\t')
              if r['status']=='Approved' and r['locus_group']=='protein-coding gene']
    rows.sort(key=lambda r:r['symbol'])
    genes=np.array([r['symbol'] for r in rows])
    assert len(genes)==len(set(genes))==len({r['hgnc_id'] for r in rows})==19301
    catalog={r['symbol']:(r['ensembl_gene_id'],set(r['uniprot_ids'].split('|'))-{''}) for r in rows}
    evidence=load_evidence(prior/'sources',ROOT/CHASE)
    assert set(genes)==set(evidence.catalog)
    def lookup(source):
        return np.array([source.get(g,np.nan) for g in genes],float)
    spans=lookup(evidence.spans)
    demand=lookup(evidence.demand)
    meta=dict(genes=genes,hgnc_id=np.array([r['hgnc_id'] for r in rows]),
              ensembl=np.array([r['ensembl_gene_id'] for r in rows]),
              chromosome=np.array([chromosome(r['location']) for r in rows]),
              modeled=np.isin(genes,sorted({g for _,g in evidence.transcription})),
              span_bp=spans,delay_min=np.minimum(120.,2.+spans/2000.),
              rna_half_min=lookup(evidence.rna_minutes),protein_half_min=lookup(evidence.protein_minutes),
              demand=demand,demand_fraction=demand/np.nansum(demand))
    with (prior/'issued/kinetics.csv').open() as f:
        compare_original(meta,list(csv.DictReader(f)))
    layers={'signaling':signed(genes,evidence.signaling),'transcription':signed(genes,evidence.transcription)}
    np.testing.assert_array_equal(layers['transcription'].getnnz(1)>0,meta['modeled'])
    return meta,catalog,layers


def basal(prior,ncbi,catalog):
    confirm_growth(ncbi/GEO)
    with tarfile.open(prior/RULER) as f:
        member,=f.getmembers()
        assert member.isfile() and member.size==766024
        with io.TextIOWrapper(f.extractfile(member)) as stream:
            protein=[(r['accession'],r['gene'],r['cn']) for r in csv.DictReader(stream)]
    assert len(protein)==12233
    channels=[read_gene_table(ncbi/RNA,'RNA'),read_gene_table(ncbi/RPF,'RPF'),protein]
    raw=np.column_stack([basal_values(records,catalog,i==2) for i,records in enumerate(channels)])
    ranked=raw.copy()
    for i,records in enumerate(channels):
        known=translate_table(records,catalog,i==2)
        positive=raw[:,i]>0
        ranked[positive,i]=2*(rankdata(raw[positive,i])-.5)/positive.sum()
        np.testing.assert_allclose(ranked[:,i],[known.get(g,np.nan) for g in catalog],atol=1e-14,rtol=0.)
    assert np.isfinite(raw).sum(0).tolist()==[17142,17142,8458]
    return dict(basal=raw,basal_rank=ranked,basal_columns=np.array(['rna_rpkm','footprint_rpkm','protein_copies']))


def identifier_view(records,index,n,pathways):
    hits=set()
    counts=dict(mapped_rows=0,unmapped_rows=0)
    for identifier,key,url,title,evidence,species in records:
        if species!='Homo sapiens' or not key.startswith('R-HSA-') or key not in pathways:
            raise ValueError('Unexpected identifier or species')
        if identifier in index:
            hits.add((index[identifier],pathways[key]))
            counts['mapped_rows']+=1
        else:
            counts['unmapped_rows']+=1
    return binary(hits,(n,len(pathways))),counts


def pathways(archive,public,catalog):
    with gzip.open(public/'ReactomePathways.txt.human.gz','rt') as f:
        titles={k:title for k,title,species in csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE)
                if species=='Homo sapiens' and k.startswith('R-HSA-')}
    ids=sorted(titles)
    assert len(ids)==2889
    positions={k:j for j,k in enumerate(ids)}
    with (archive/'ReactomePathwaysRelation.txt').open() as f:
        edges=[(p,c) for p,c in csv.reader(f,delimiter='\t') if p.startswith('R-HSA-') or c.startswith('R-HSA-')]
    assert len(edges)==2905 and set(ids)=={key for pair in edges for key in pair}
    members={}
    with zipfile.ZipFile(archive/'ReactomePathways.gmt.zip') as f:
        for line in f.read('ReactomePathways.gmt').decode().splitlines():
            title,key,*genes=line.split('\t')
            if key.startswith('R-HSA-'):
                if key in members or key not in titles:
                    raise ValueError('Ambiguous GMT set')
                members[key]=set(genes)-{''}
    graph,minimum,maximum=hierarchy(ids,edges,members)
    idx={g:i for i,g in enumerate(catalog)}
    pairs=((idx[g],positions[key]) for key,group in members.items() for g in group if g in idx)
    layers=dict(pathways=binary(pairs,(len(catalog),len(ids))),hierarchy=graph)
    meta=dict(pathway_ids=np.array(ids),pathway_names=np.array([titles[key] for key in ids]),
              min_depth=minimum,max_depth=maximum,is_leaf=graph.getnnz(1)==0,
              has_gmt=np.array([k in members for k in ids]))
    symbols=set().union(*members.values())
    stats=dict(gmt_symbols=len(symbols),unmatched_symbols=len(symbols-idx.keys()),gmt_sets=len(members),
               roots=int((minimum==0).sum()),depth=int(maximum.max()),multi_parent=int((graph.getnnz(0)>1).sum()),
               leaves=int(meta['is_leaf'].sum()),sets_without_gmt=int((~meta['has_gmt']).sum()))
    lookups={'Ensembl':unique_index((ids[0],i) for i,ids in enumerate(catalog.values())),
             'UniProt':unique_index((uid,i) for i,(_,accessions) in enumerate(catalog.values()) for uid in accessions)}
    for label,lookup in lookups.items():
        with gzip.open(public/(label+'2Reactome_All_Levels.txt.human.gz'),'rt') as f:
            view,counts=identifier_view(csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE),lookup,len(idx),positions)
        layers['pathways_'+label.lower()]=view
        counts['exact_primary_edges']=view.multiply(layers['pathways']).nnz
        stats[label]=counts
    return meta,layers,stats,sorted(symbols-idx.keys())


def layer_summary(name,tag,layers,meta,complete,seed):
    matrix=layers[name]
    first,use=representatives(matrix,complete)
    meta[tag+'_first'],meta[tag+'_use']=first,use
    old=meta['modeled']
    null,order=shuffled(matrix,old,use,seed)
    meta[tag+'_shuffle_index']=order
    layers[name+'_shuffle']=null
    for keep in (use,np.ones_like(use)):
        primary,control=matrix[:,keep],null[:,keep]
        for a,b in [(primary,control),(primary[old],control[old])]:
            for axis in (0,1):
                np.testing.assert_array_equal(a.getnnz(axis),b.getnnz(axis))
    size=matrix.getnnz(0)
    values,support=peer_mean(matrix[:,use],np.ones(len(old)),old)
    reach=(support>0)&~old
    np.testing.assert_allclose(values[reach],1.)
    meta[tag+'_reachable']=reach
    duplicate=(first>=0)&(first!=np.arange(len(size)))
    return dict(seed=seed,empty=int(sum(size==0)),singletons=int(sum(size==1)),broad=int(sum(size>300)),
                partial=int(sum((size>0)&~complete)),duplicates=int(sum(duplicate)),selected=int(sum(use)),
                reachable_outside=int(sum(reach)),fixed_rows=int(sum(np.arange(len(old))==order)),
                changed_rows=int(sum((null!=matrix).getnnz(1)>0)),edges_replaced=(null!=matrix).nnz//2)


def coverage(meta,layers):
    report={}
    for key,mask in [('all',np.ones_like(meta['modeled'])),('original',meta['modeled']),('other',~meta['modeled'])]:
        b=meta['basal'][mask]
        rows=dict(size=int(mask.sum()),basal_observed=np.isfinite(b).sum(0).tolist(),
                  basal_zero=(b==0).sum(0).tolist(),basal_any=int(np.isfinite(b).any(1).sum()),
                  basal_all=int(np.isfinite(b).all(1).sum()))
        for field in ('rna_half_min','protein_half_min','span_bp','demand'):
            rows[field]=int(np.isfinite(meta[field][mask]).sum())
        rows['both_half_times']=int((np.isfinite(meta['rna_half_min'][mask]) & np.isfinite(meta['protein_half_min'][mask])).sum())
        for layer,m in layers.items():
            if layer!='hierarchy':
                rows[layer]=int((m.getnnz(1)[mask]>0).sum())
        link=(layers['pathways'].getnnz(1)>0)|(layers['gpr'].getnnz(1)>0)
        rows['either_primary']=int(link[mask].sum())
        rows['reachable_from_original']=int((meta['gpr_reachable']|meta['pathway_reachable'])[mask].sum())
        report[key]=rows
    return report


def save(output,meta,layers,model,leaf_map,unknown):
    output.mkdir(exist_ok=False)
    with (output/'metadata.npz').open('xb') as stream:
        np.savez_compressed(stream,**meta)
    with np.load(output/'metadata.npz') as replay:
        assert set(replay.files)==set(meta)
        for key,value in meta.items():
            np.testing.assert_array_equal(replay[key],value)
    for name,m in layers.items():
        path=output/(name+'.npz')
        sparse.save_npz(path,m)
        stored=sparse.load_npz(path)
        assert stored.format=='csr' and stored.shape==m.shape and (stored!=m).nnz==0
        assert m.has_canonical_format and np.isfinite(m.data).all()
    with (output/'gpr_lookup.tsv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(leaf_map[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(leaf_map)
    with (output/'gpr_rules.json').open('x') as stream:
        json.dump(dict(zip(model.reaction_ids,model.rules,strict=True)),stream,allow_nan=False)
    (output/'unmatched_gmt_symbols.txt').write_text(''.join(g+'\n' for g in unknown))
    return {f.name:digest(f) for f in sorted(output.iterdir())}


def build(base,public,output):
    if not __debug__:
        raise RuntimeError('Assertions required')
    prefix='analyses/2026-12-18-systems-'
    prior=base/(prefix+'cell')
    metabolic=base/(prefix+'metabolic/sources')
    gmt=base/'source-archives/2026-11-28-competitive-crispri'
    ncbi=base/'backups/2026-11-19T134954Z-flat90-myc/assay-sources/transfer/ncbi'
    code=PINNED|{k:digest(ROOT/k) for k in FILES}
    source={prior/'sources'/k:pin for k,pin in SOURCES.items()}
    source[prior/'issued/kinetics.csv']='0629f917f0218f5d69baaf0a6bcfee2db50498ae99d846bac8710dd380cf6447'
    source.update({metabolic/k:PINS[k] for k in ('mcf10a_regp20.mat','human1_genes.tsv')})
    source.update({ncbi/k:pin for k,pin in ACCESSIONS.items()})
    authenticate({public/'source.json':PUBLIC})
    records=json.loads((public/'source.json').read_bytes())['files']
    pins={'source.json':PUBLIC}
    for name,record in records.items():
        if 'human_sha256' in record:
            pins[name+'.human.gz']=record['human_sha256']
        else:
            source[gmt/name]=record['full_sha256']
    all_files=source|{ROOT/k:v for k,v in code.items()}|{public/k:v for k,v in pins.items()}
    authenticate(all_files)
    print('Verified sources',len(all_files),flush=True)
    meta,catalog,layers=coding_axis(prior)
    meta.update(basal(prior,ncbi,catalog))
    print('Genes and basal measurements',len(catalog),flush=True)
    axes,mapping,reactome,unknown=pathways(gmt,public,catalog)
    meta.update(axes)
    layers.update(mapping)
    print('Reactome',reactome,flush=True)
    model=load_model(metabolic,context='mcf10a')
    mapping,complete,leaves=reaction_bindings(model,meta['genes'],meta['ensembl'])
    meta.update(gpr_complete=complete,reaction_ids=np.array(model.reaction_ids))
    layers.update(mapping)
    combined=dict(reactome=reactome,coverage_rules=dict(
        leaves=len(leaves),exact=sum(r['both']>=0 for r in leaves),
        complete=int(complete.sum()),ruled=sum(r is not None for r in model.rules)))
    combined['pathway_graph']=layer_summary('pathways','pathway',layers,meta,np.ones(len(meta['pathway_ids']),bool),622)
    combined['gpr_graph']=layer_summary('gpr','gpr',layers,meta,complete,1622)
    combined['coverage']=coverage(meta,layers)
    combined['layers']={name:dict(shape=list(m.shape),nnz=m.nnz,density=m.nnz/float(np.prod(m.shape)))
                        for name,m in layers.items()}
    print('Primary graphs',combined['pathway_graph'],combined['gpr_graph'],flush=True)
    print('Coverage',combined['coverage'],flush=True)
    authenticate(all_files)
    files=save(output,meta,layers,model,leaves,unknown)
    report=dict(study=622,files=files,code=code,public=pins,
                sources={str(k.relative_to(base)):v for k,v in source.items()},
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,**combined)
    with (output/'issued.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('Issued',digest(output/'issued.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('public',type=Path)
    parser.add_argument('output',type=Path)
    build(**vars(parser.parse_args()))
