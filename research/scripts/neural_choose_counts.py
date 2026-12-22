"""Aggregate original CHOOSE RNA counts by externally supplied cell and guide labels."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from scipy.sparse import csc_matrix


def index(source, directory):
    """Recover the assay and its original cell metadata from the full verified release."""
    from ucla_npc_rds import MappedXDR,annotations,read_slots,strings
    released='ea870489df15ec531ef638554e585e55'
    checksum=hashlib.md5()
    with source.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8<<20),b''):
            checksum.update(chunk)
        if checksum.hexdigest()!=released:
            raise ValueError('CHOOSE RNA source differs from the Zenodo release')
        reader=MappedXDR(stream)
        raw,cells,meta=read_slots(reader)
        origin=np.frombuffer(reader.file,dtype='u1',count=1).__array_interface__['data'][0]
        genes,barcodes=map(strings,raw['Dimnames'].value)
        if cells!=barcodes:
            raise ValueError('Seurat assay and metadata barcodes disagree')
        offsets={}
        for key in ('i','p','x'):
            array=raw[key].value
            offsets[key]=dict(offset=int(array.__array_interface__['data'][0]-origin),
                              length=len(array),dtype=array.dtype.str)
        directory.mkdir(parents=True,exist_ok=True)
        layout=dict(arrays=offsets,cells=len(cells),features=len(genes),source_md5=released)
        (directory/'raw-layout.json').write_text(json.dumps(layout,indent=2)+'\n')
        (directory/'raw-rna-genes.txt').write_text('\n'.join(genes)+'\n')
        (directory/'raw-cells.txt').write_text('\n'.join(cells)+'\n')
        fields=['orig.ident','gRNA','celltype_cl_refined','lineage']
        with gzip.open(directory/'cell-annotations.tsv.gz','wt') as stream:
            writer=csv.writer(stream,delimiter='\t')
            writer.writerow(['barcode',*fields])
            writer.writerows(zip(cells,*(annotations(meta[k]) for k in fields)))


def induction_labels(samples, libraries):
    """Match complete library tokens to the laboratory's deposited transcriptome labels."""
    observed={key:set() for key in libraries}
    for row in samples:
        if row['Characteristics[sample information]']!='transcriptome':
            continue
        tokens=set(re.findall(r'[0-9]+',row['Assay Name']))
        for key in tokens & libraries:
            observed[key].add(row['Characteristics[stimulus]'])
    output={}
    for key, values in observed.items():
        if len(values)!=1:
            raise ValueError(f'Ambiguous induction for library {key}: {values}')
        label=next(iter(values))
        if label.startswith('induced eCas9'):
            output[key]='on'
        elif label.startswith('uninduced eCas9'):
            output[key]='off'
        else:
            raise ValueError(f'Unrecognized deposited induction label {label}')
    return output


def select(annotations, manifest, raw_genes, bank, directory):
    with gzip.open(annotations,'rt') as stream:
        cells=list(csv.DictReader(stream,delimiter='\t'))
    libraries={r['orig.ident'] for r in cells}
    with manifest.open() as stream:
        induction=induction_labels(csv.DictReader(stream,delimiter='\t'),libraries)
    targets=sorted({r['gRNA'] for r in cells}-{'Control2'})
    census=Counter(raw_genes.read_text().splitlines())
    with np.load(bank) as archive:
        genes=[g for g in archive['genes'].tolist() if census[g]==1 and g not in targets]
    directory.mkdir(exist_ok=True,parents=True)
    by_lineage={'inhibitory':'ventral','excitatory':'dorsal'}
    included={'ccvRG','vRG','ccRG','oRG','RG'}
    with gzip.open(directory/'selected-cells.tsv.gz','wt') as stream:
        writer=csv.writer(stream,delimiter='\t')
        writer.writerow(['barcode','batch','lineage','target','status'])
        for row in cells:
            if row['celltype_cl_refined'] in included:
                lib=row['orig.ident']
                target='NT' if row['gRNA']=='Control2' else row['gRNA']
                writer.writerow([row['barcode'],lib,by_lineage[row['lineage']],target,induction[lib]])
    panel=dict(targets=targets,genes=genes,all_libraries=sorted(libraries,key=int),induction=induction)
    (directory/'selected-panel.json').write_text(json.dumps(panel,indent=2)+'\n')


def group_profiles(raw, gene_indices, columns, groups, depth, chunk_size=1024):
    if len(set(columns))!=len(columns):
        raise ValueError('Duplicate selected cell')
    if not len(columns) or len(columns)!=len(groups) or not np.array_equal(np.unique(groups),np.arange(groups.max()+1)):
        raise ValueError('Invalid biological group axis')
    order=np.argsort(columns)
    counts=np.bincount(groups)
    total=np.zeros((len(counts),len(gene_indices)),dtype=float)
    for begin in range(0,len(order),chunk_size):
        take=order[begin:begin+chunk_size]
        x=raw[:,columns[take]].astype(float)
        if not np.isfinite(x.data).all() or np.any(x.data<0) or not np.array_equal(x.data,np.floor(x.data)):
            raise ValueError('RNA UMI matrix must contain finite nonnegative integers')
        sizes=np.asarray(x.sum(axis=0)).ravel()
        if np.any(sizes<=0):raise ValueError('Selected cell has zero raw RNA depth')
        # The denominator covers the full RNA library, including genes outside the benchmark.
        x.data=np.log1p(x.data*np.repeat(depth/sizes,np.diff(x.indptr)))
        design=csc_matrix((np.ones(len(take)),(np.arange(len(take)),groups[take])),shape=(len(take),len(counts)))
        total+=(x[gene_indices,:]@design).T.toarray()
    return total/counts[:,None],counts


def assemble(source, layout, plan, bank, output):
    meta=json.loads((layout/'raw-layout.json').read_text())
    genes=(layout/'raw-rna-genes.txt').read_text().splitlines()
    cells=(layout/'raw-cells.txt').read_text().splitlines()
    targets=json.loads((plan/'selected-panel.json').read_text())
    required=targets['genes']
    cidx={v:i for i,v in enumerate(cells)}
    gidx={v:i for i,v in enumerate(genes)}
    counts=Counter(genes)
    if len(cidx)!=len(cells) or any(counts[g]!=1 for g in required):raise ValueError('Ambiguous RNA axis')
    with gzip.open(plan/'selected-cells.tsv.gz','rt') as f: selections=list(csv.DictReader(f,delimiter='\t'))
    groupkeys=sorted({(r['batch'],r['lineage'],r['target'],r['status']) for r in selections})
    lookup={g:i for i,g in enumerate(groupkeys)}
    groups=np.array([lookup[(r['batch'],r['lineage'],r['target'],r['status'])] for r in selections])
    cols=np.array([cidx[r['barcode']] for r in selections])
    parts={}
    for k,d in meta['arrays'].items():
        parts[k]=np.memmap(source,mode='r',dtype=d['dtype'],offset=d['offset'],shape=(d['length'],))
    if len(parts['p'])!=len(cells)+1 or parts['p'][-1]!=len(parts['x']) or len(parts['x'])!=len(parts['i']):
        raise ValueError('Invalid sparse RNA layout')
    raw=csc_matrix((parts['x'],parts['i'],parts['p']),shape=(len(genes),len(cells)))
    means,sizes=group_profiles(raw,np.array([gidx[g] for g in required]),cols,groups,53912.)
    with np.load(bank) as b: queries=sorted(set(b['targets']) & set(targets['targets']))
    axes=dict(zip(('batch','lineage','target','status'),map(np.array,zip(*groupkeys))))
    np.savez_compressed(output,genes=np.array(required),size=sizes,means=means,queries=np.array(queries),
                        all_libraries=np.array(targets['all_libraries']),**axes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    for name,params in [('index',['source','directory']),('select',['annotations','manifest','raw_genes','bank','directory']),
                        ('assemble',['source','layout','plan','bank','output'])]:
        parser=sub.add_parser(name)
        for k in params:
            parser.add_argument(k,type=Path)
    args=vars(p.parse_args())
    operation=args.pop('operation')
    {'index':index,'select':select,'assemble':assemble}[operation](**args)
