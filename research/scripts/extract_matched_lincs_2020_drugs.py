"""Read the later LINCS preparation for the frozen MEK and palbociclib physical wells."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from extract_lincs_release_wells import MATRIX_URL, MATRIX_BYTES, MATRIX_ETAG, registered_positions, chunk_values
from extract_signed_lincs_drug_panels import signature
from freeze_lincs_mek_inhibitors import DRUGS


def retained(plates, info, name, identifier):
    permitted={}
    all_wells=set()
    for plate, roster in plates.items():
        samples={well:float(dose) for dose,well in roster['drug'].items()}
        samples.update({well:None for well in roster['DMSO']})
        for well,dose in samples.items():
            all_wells.add(well)
            if well not in info:
                continue
            row=info[well]
            if (row['sample_id']!=well or row['det_plate']+':'+row['det_well']!=well or row['det_plate']!=plate or
                row['cell_iname']!='MCF10A' or row['pert_time_unit']!='h' or float(row['pert_time'])!=roster['hours'] or
                row['qc_pass'] not in ('0','1')):
                raise ValueError('Source cell, QC or plate identity mismatch')
            if dose is None:
                if row['pert_type']!='ctl_vehicle' or row['pert_id']!='DMSO' or row['cmap_name']!='DMSO':
                    raise ValueError('Different registered 2020 vehicle')
            elif (row['pert_type']!='trt_cp' or row['pert_id']!=identifier or row['cmap_name'].casefold()!=name.casefold()
                  or row['pert_dose_unit']!='uM' or float(row['pert_dose'])!=dose):
                raise ValueError('Different registered 2020 treatment '+well)
            permitted[well]=row
    return all_wells,permitted


if __name__=='__main__':
    import fsspec
    import h5py
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('instance_metadata',type=Path)
    cli.add_argument('gene_metadata',type=Path)
    cli.add_argument('output',type=Path)
    for label in ('mek','ktr','myc','palbo'):
        cli.add_argument('--'+label,type=Path,required=True)
        cli.add_argument('--'+label+'-sha',required=True)
    args=cli.parse_args()
    models={label:signature(getattr(args,label),getattr(args,label+'_sha')) for label in ('mek','ktr','myc','palbo')}
    instances=json.loads(args.instance_metadata.read_bytes())
    genes=json.loads(args.gene_metadata.read_bytes())
    targets=models['mek']['gene_to_entrez']
    if (instances['sha256']!='2676189e8ea4a4cfdafc6c7e1b9f1776f4459ebfe4f79f6a736c3f3a732d3249' or
        genes['sha256']!='e739d06bad42ff9285c00b778e65d8999425062a3375cc7e7cdab0e7154490b5' or
        models['palbo']['gene_to_entrez']!=targets):
        raise ValueError('Gene registration or whole metadata origin changed')
    if any(genes['kept'][eid]['feature_space']!='landmark' or genes['kept'][eid]['gene_symbol']!=g for g,eid in targets.items()):
        raise ValueError('Incorrect 2020 landmark membership')
    plates=dict(models['mek']['plates'],palbociclib=models['palbo']['plates'])
    compounds=dict(DRUGS,palbociclib=('palbociclib','BRD-K51313569'))
    groups={d:retained(r,instances['kept'],*compounds[d]) for d,r in plates.items()}
    expected=set.union(*(record[0] for record in groups.values()))
    with fsspec.open(MATRIX_URL,'rb',block_size=262144) as remote,h5py.File(remote,'r') as hdf:
        matrix=hdf['/0/DATA/0/matrix']
        if remote.size!=MATRIX_BYTES or matrix.shape!=(3026460,12328) or matrix.chunks!=(262,1000):
            raise ValueError('2020 matrix layout changed')
        rows=registered_positions(hdf['/0/META/ROW/id'],set(targets.values()))
        columns=registered_positions(hdf['/0/META/COL/id'],expected)
        if rows.keys()!=set(targets.values()) or columns.keys()!=instances['kept'].keys():
            raise ValueError('2020 matrix and physical sample table disagree')
        values=chunk_values(matrix,columns,rows,matrix.chunks)
    for d,(full_wells,meta) in groups.items():
        chosen={g:{w:v[w] for w in sorted(meta)} for g,v in values.items()}
        source=dict(release='Broad LINCS2020 Level 3',treatment=d,url=MATRIX_URL,matrix_etag=MATRIX_ETAG,matrix_bytes=MATRIX_BYTES,
                    forecast_sha256=args.palbo_sha if d=='palbociclib' else args.mek_sha,
                    additional_myc_forecast_sha256=args.myc_sha if d!='palbociclib' else None,
                    conditional_forecast_sha256=args.ktr_sha if d=='PD0325901' else None,
                    geneinfo=genes,instinfo={**instances,'kept':meta},row_positions=rows,column_positions={k:columns[k] for k in meta},
                    missing_registered_wells=sorted(full_wells-meta.keys()))
        body=gzip.compress(json.dumps(dict(genes=chosen,sources=source),separators=(',',':'),sort_keys=True,allow_nan=False).encode(),mtime=0)
        dest=args.output/f'lincs_{d.lower()}_level3_2020_wells.json.gz'
        if dest.exists() and dest.read_bytes()!=body:
            raise ValueError('Different 2020 drug readback exists')
        dest.write_bytes(body)
        print(d,len(meta),sha256(body).hexdigest())
