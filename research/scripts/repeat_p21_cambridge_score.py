"""Freeze all 90 Cambridge forecasts, then score independently measured nuclear p21."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from scipy import ndimage
import tifffile

from repeat_p21_cambridge_source import BASE, MIRROR, fetch
from repeat_p21_cross_sectional_score import verify_kumo
from repeat_p21_external_score import field_metrics
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

NOMINEE='phase_blend_rpe_intact'
READOUTS=('full','core','background')


def freeze(folder):
    p=folder/'cambridge_packet.npz';pm=json.loads(p.with_suffix('.json').read_text())
    if pm['packet']!=digest(p) or pm['query_p21_read'] or not (folder/'measurement_audit.json').exists():
        raise ValueError('Nuclear input audit is incomplete')
    with np.load(p) as b:ids=b['ids'];train=b['train_ids'];fields=b['fields']
    names=[];values=[];receipts={}
    for kind in ('conventional','kumo_medium','tabicl'):
        bank=(folder if kind=='conventional' else folder/'public')/('cambridge_'+kind+'.npz')
        side=bank.with_suffix('.json');r=json.loads(side.read_text())
        if digest(bank)!=r['output'] or r.get('input',r.get('packet'))!=digest(p) or r['query_p21_read']:
            raise ValueError(kind)
        with np.load(bank) as b:
            np.testing.assert_equal(b['ids'],ids)
            if kind!='conventional':np.testing.assert_equal(b['train_ids'],train)
            labels=b['names'].tolist();v=b['values']
            if kind=='kumo_medium':
                if b['quantiles'].shape!=(len(ids),999):raise ValueError('Incomplete native quantiles')
                verify_kumo(b['quantiles'],v[:,labels.index('kumo_medium/median')],v[:,labels.index('kumo_medium/quantile_average')])
            if v.shape!=(len(ids),len(labels)) or not np.isfinite(v).all():raise ValueError(kind)
            names.extend(labels);values.append(v)
        for key in (bank,side):receipts[str(key.relative_to(folder))]=digest(key)
    if len(set(names))!=90 or NOMINEE not in names:raise ValueError('Invalid equal-input competitor field')
    out=folder/'cambridge_frozen.npz';save_npz(out,dict(ids=ids,fields=fields,names=np.array(names),values=np.column_stack(values)))
    save_json(folder/'issue_manifest.json',dict(banks=receipts,frozen=digest(out),input=digest(p),source=digest(folder/'input_images.json'),
              audit=digest(folder/'measurement_audit.json'),registration=digest(folder/'registration.md'),nominee=NOMINEE,methods=names))


def marker_endpoints(labels,signal,objects):
    """Measure one raw image on prespecified nuclear masks with a local exterior background."""
    bounds=ndimage.find_objects(labels);out=[]
    for obj in objects:
        slices=bounds[obj-1]
        area=tuple(slice(max(0,s.start-6),min(int(n),s.stop+6)) for s,n in zip(slices,labels.shape))
        local=labels[area];image=signal[area];nucleus=local==obj
        inside=ndimage.distance_transform_edt(nucleus)
        outside=ndimage.distance_transform_edt(~nucleus)
        core=inside>3;ring=(outside>=2)&(outside<=5)&(local==0)
        full=float(image[nucleus].mean())
        out.append([full,float(image[core].mean()) if core.any() else np.nan,
                    full-float(np.median(image[ring])) if ring.any() else np.nan])
    return np.array(out)


def missing_pixel_bytes(path):
    with tifffile.TiffFile(path) as stack:
        page=stack.pages[0]
        required=max(offset+count for offset,count in zip(page.dataoffsets,page.databytecounts,strict=True))
    return max(0,required-path.stat().st_size)


def recover_short_frame(path,relative):
    """Distinguish a truncated transfer from a physically truncated published image."""
    local=digest(path);checks=[]
    for base in (BASE,MIRROR):
        url=base+quote(relative,safe='/')
        for attempt in range(5):
            try:
                with urlopen(Request(url,headers={'User-Agent':'Virtual-human-cell research'}),timeout=25) as response:
                    body=response.read(12_000_001)
                break
            except OSError:
                if attempt==4:raise
                time.sleep(attempt+1)
        if not body or len(body)>12_000_000:raise ValueError('Invalid native frame length')
        checksum=hashlib.sha256(body).hexdigest()
        checks.append(dict(url=url,bytes=len(body),sha256=checksum))
        if checksum!=local:
            candidate=path.with_suffix('.recheck')
            candidate.write_bytes(body)
            if missing_pixel_bytes(candidate):raise ValueError('Archive routes disagree on the truncated image')
            path.replace(path.with_suffix('.truncated_transfer'))
            candidate.replace(path)
            return None
    return dict(missing_pixel_bytes=missing_pixel_bytes(path),archive=checks)


def outcomes(folder):
    manifest=folder/'issue_manifest.json';ref=json.loads((folder/'issue_restore.json').read_text())
    if ref['issue_manifest']!=digest(manifest):raise ValueError('Predictions have no signed freeze')
    issued=json.loads(manifest.read_text());packed=folder/'cambridge_frozen.npz'
    if issued['frozen']!=digest(packed):raise ValueError('Frozen bank changed')
    with np.load(packed) as b:ids=b['ids'];fields=b['fields']
    geometry=json.loads((folder/'field_geometry.json').read_text())
    masks=json.loads((folder/'cambridge_packet.json').read_text())['masks'];values=np.full((len(ids),3),np.nan);image_hashes={}
    selected=[]
    for plate,g in geometry['plates'].items():
        for row in g['fields']:
            field=f"{row['line']}/{plate}/{row['well']}/{row['field']}"
            idx=np.flatnonzero(fields==field)
            if not len(idx):continue
            name=row['channels']['3']['file']
            file=folder/'endpoint_images'/plate/name
            mask=folder/'masks'/f"{plate}_{row['well']}_{row['field']}.npz"
            selected.append((idx,file,'p21/'+plate+'/'+name,mask))
    # Transfer only the preissued fields, after the signed freeze above. Decode one image at a time.
    def retrieve(entry):
        _,file,relative,_=entry
        fetch(file,relative)
    if len({file.name for _,file,_,_ in selected})!=len(selected):
        raise ValueError('Duplicate native endpoint filename')
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(retrieve,selected))
    available=np.ones(len(ids),bool);missing={}
    for idx,file,relative,mask in selected:
        if masks[mask.stem]!=digest(mask):raise ValueError('Nuclear roster changed')
        if missing_pixel_bytes(file):
            evidence=recover_short_frame(file,relative)
            if evidence:
                available[idx]=False;missing[file.name]=evidence;image_hashes[file.name]=digest(file)
                continue
        signal=tifffile.imread(file)
        with np.load(mask) as b:labels=b['labels']
        if signal.dtype!=np.uint16 or signal.shape!=labels.shape:raise ValueError('Unmatched p21 optical field')
        objs=np.asarray([int(s.rsplit('/',1)[1]) for s in ids[idx]])
        values[idx]=marker_endpoints(labels,signal,objs);image_hashes[file.name]=digest(file)
    np.testing.assert_equal(np.isfinite(values[:,0]),available)
    if not available.any():raise ValueError('No primary field is measurable')
    out=folder/'cambridge_outcomes.npz';save_npz(out,dict(ids=ids,fields=fields,names=np.array(READOUTS),values=values))
    save_json(out.with_suffix('.json'),dict(output=digest(out),issue=digest(manifest),images=image_hashes,
              unavailable_archive_images=missing,planned_cells=len(ids),measured_cells=int(available.sum())))


def block_mean(keys,values):
    rows={tuple(k):v for k,v in zip(keys,values)}
    for _ in range(len(keys[0])):
        grouped={}
        for k,v in rows.items():grouped.setdefault(k[:-1],[]).append(v)
        rows={k:np.mean(v,axis=0) for k,v in grouped.items()}
    return rows[()]


def draw_scores(keys,values,rng,n):
    lines=sorted({k[0] for k in keys});total=np.zeros((n,values.shape[1]))
    for line in lines:
        plates=sorted({k[1] for k in keys if k[0]==line})
        plate_draw=rng.integers(len(plates),size=(n,len(plates)))
        for i,plate in enumerate(plates):
            rows,_=np.nonzero(plate_draw==i)
            wells=sorted({k[2] for k in keys if k[:2]==(line,plate)})
            well_draw=rng.integers(len(wells),size=(len(rows),len(wells)))
            for j,well in enumerate(wells):
                slot,_=np.nonzero(well_draw==j)
                group=values[[z for z,k in enumerate(keys) if k[:3]==(line,plate,well)]]
                chosen=rng.integers(len(group),size=(len(slot),len(group)))
                if len(slot):
                    weight=1/(len(lines)*len(plates)*len(wells))
                    np.add.at(total,rows[slot],group[chosen].mean(axis=1)*weight)
    return total


def score(folder):
    source=folder/'cambridge_frozen.npz';endpoint=folder/'cambridge_outcomes.npz'
    manifest=json.loads((folder/'issue_manifest.json').read_text());note=json.loads(endpoint.with_suffix('.json').read_text())
    if digest(source)!=manifest['frozen'] or digest(endpoint)!=note['output'] or note['issue']!=digest(folder/'issue_manifest.json'):
        raise ValueError('Different frozen field or endpoint')
    with np.load(source) as s,np.load(endpoint) as e:
        np.testing.assert_equal(e['ids'],s['ids']);np.testing.assert_equal(e['fields'],s['fields'])
        ids,names,v,fields=s['ids'],s['names'].tolist(),s['values'],s['fields'];y=e['values']
    nominee=names.index(NOMINEE);alt=np.setdiff1d(np.arange(len(names)),[nominee])
    audit_doc=json.loads((folder/'measurement_audit.json').read_text())
    dates={p:v['date'] for p,v in audit_doc['geometry_per_plate'].items()}
    audits={};arrays={};cellcounts={};group_details={};common=np.isfinite(y).all(axis=1)
    scopes=[(key,i,np.isfinite(y[:,i])) for i,key in enumerate(READOUTS)]
    scopes.extend((key+'_common',i,common) for i,key in enumerate(READOUTS))
    for scope,i,observed in scopes:
        field_rows=[];keys=[];amount=0;flat=0
        for field in sorted(set(fields)):
            keep=(fields==field)&observed
            if sum(keep)<8:continue
            keys.append(tuple(field.split('/')));amount+=sum(keep);flat+=int(np.ptp(y[keep,i])==0)
            field_rows.append(field_metrics(y[keep,i],v[keep]))
        metrics=np.asarray(field_rows);arrays[scope]=metrics;arrays[scope+'_fields']=np.array(['/'.join(k) for k in keys])
        report={};cellcounts[scope]=dict(observed_cells=int(sum(observed)),scored_cells=int(amount),fields=len(keys),constant_targets=flat)
        for line in ('both','HMEC','MCF7'):
            selected=[j for j,k in enumerate(keys) if line=='both' or k[0]==line];k=[keys[j] for j in selected];m=metrics[selected]
            centers=block_mean(k,m);point=centers[0];rival=int(alt[np.argmax(point[alt])]);rng=np.random.default_rng(93071)
            draws=np.vstack([draw_scores(k,m[:,0],rng,32) for _ in range(128)])
            gains=draws[:,nominee,None]-draws;gap=draws[:,nominee]-draws[:,alt].max(axis=1)
            methods={}
            for j,name in enumerate(names):
                methods[name]=dict(spearman=float(point[j]),rank=int(1+np.sum(point>point[j])),mae=float(centers[1,j]),concordance=float(centers[2,j]),
                    spearman_95=np.quantile(draws[:,j],[.025,.975]).tolist(),nominee_minus_method_95=np.quantile(gains[:,j],[.025,.975]).tolist())
            rep=dict(nominee=NOMINEE,methods=methods,strongest_competitor=names[rival],gain=float(point[nominee]-point[rival]),
                     reselected_gain_95=np.quantile(gap,[.025,.975]).tolist())
            if line=='both' and scope=='full' and rep['gain']>0:
                # The requested extreme-tail check only needs one scalar gap per true paired draw.
                tails=np.empty(1048576)
                for start in range(0,len(tails),128):
                    sampled=draw_scores(k,m[:,0],rng,128);tails[start:start+128]=sampled[:,nominee]-sampled[:,alt].max(axis=1)
                rep['family_adjusted_lower']=float(np.quantile(tails,.05/(93*94)))
                rep['one_sided_p']=(1+int(np.sum(tails<=0)))/(1+len(tails))
            report[line]=rep
        audits[scope]=report
        group_details[scope]={}
        for key in ('plate','date'):
            labels=[k[1] if key=='plate' else dates[k[1]] for k in keys]
            strata={}
            for label in sorted(set(labels)):
                rows=[j for j,name in enumerate(labels) if name==label]
                selection=[keys[j] for j in rows];center=block_mean(selection,metrics[rows])
                strata[label]=dict(lines=sorted({k[0] for k in selection}),plates=len({k[1] for k in selection}),
                    fields=len(rows),spearman=center[0].tolist(),mae=center[1].tolist(),concordance=center[2].tolist())
            group_details[scope][key]=strata
    table=folder/'cambridge_field_metrics.npz';save_npz(table,dict(names=np.asarray(names),metrics=np.asarray(['spearman','mae','concordance']),**arrays))
    detail=folder/'cambridge_plate_date_metrics.json';save_json(detail,dict(names=names,results=group_details))
    save_json(folder/'held_results.json',dict(family=93,nominee=NOMINEE,results=audits,coverage=cellcounts,fields=digest(table),strata=digest(detail),
              endpoint=digest(endpoint),roster_cells=len(ids),methods=len(names),bootstrap_unit='plate/well/field within each line'))


if __name__=='__main__':
    {'freeze':freeze,'outcomes':outcomes,'score':score}[sys.argv[1]](Path(sys.argv[2]))
