"""Recover exact day-0 Ding CSR rows over HTTP and form the registered RNA contrasts."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import h5py
import numpy as np

from competitive_arc_reference_truth import RangeFile

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284197/suppl/"
SIZE = 4450088782
MODIFIED = "Mon, 10 Nov 2025 21:05:02 GMT"
GUIDES_SHA = "866ee7f6ada6d3b113771dc9dc97778a5403af9ee68767b9e8bc1085deb680cc"
TARGETS = ["DEAF1","MEF2C","MEIS2","SOX6","TCF12","ZBTB20"]
FORECAST_SHA = "935c8d192b1d9da9b4481e2ed3e990e01a9cea57d24f8868a7988aaad04df942"


def require(ok, message):
    if not ok:
        raise ValueError(message)


class GeoFile(RangeFile):
    def fetch(self, lo, hi):
        req = Request(self.url + f"?schema={lo}-{hi}",
                      headers={"Range":f"bytes={lo}-{hi-1}", "Accept-Encoding":"identity"})
        for attempt in range(6):
            try:
                with urlopen(req, timeout=35) as stream:
                    require(stream.status == 206 and stream.headers["Content-Range"] == f"bytes {lo}-{hi-1}/{self.size}"
                            and stream.headers["Last-Modified"] == MODIFIED, "GEO object identity/range changed")
                    block = stream.read()
                require(len(block) == hi-lo, "Short GEO range")
                return block
            except (TimeoutError, OSError):
                if attempt == 5:
                    raise
                time.sleep(min(16, 2**attempt))


def obs_column(f, name):
    field = f["obs/"+name]
    if isinstance(field, h5py.Dataset):
        return field.asstr()[:] if h5py.check_string_dtype(field.dtype) else field[:]
    cats = field["categories"].asstr()[:]
    codes = field["codes"][:].astype(int)
    return np.append(cats,"")[np.where(codes >= 0, codes, len(cats))]


def guide_targets(label):
    targets=set()
    for sg in label.split(","):
        match = re.fullmatch(r"(.+)_g[0-9]+", sg)
        require(match is not None, "Unknown guide label "+sg)
        gene=match.group(1)
        targets.add("non-targeting" if gene=="Non-Targeting" else gene)
    return targets


def contrast_design(f, guide_members):
    timepoint, target = (obs_column(f,n) for n in ("timepoint","Gene_target"))
    rows = np.flatnonzero((timepoint=="D0") & np.isin(target,[*TARGETS,"non-targeting"]))
    obs = {k:obs_column(f,k)[rows] for k in ("individual","batch","batch_name","species","sgRNA","total_counts",
                                               "n_genes_by_counts","n_genes","_index")}
    obs["target"] = target[rows]
    require(len(rows)==413 and len(set(obs["individual"])) == 2 and len(set(obs["_index"]))==len(rows),
            "Registered day-0 cell data changed")
    def eligible(sgrna, target):
        called=guide_targets(sgrna)
        if target=="non-targeting":
            return called=={"non-targeting"}
        return called-{"non-targeting"}=={target}
    keep=np.asarray([eligible(s,t) for s,t in zip(obs["sgRNA"],obs["target"])])
    print("Guide audit before reading expression:", int(keep.sum()), "eligible;",
          int((~keep).sum()), "inconsistent or multitarget assignments excluded", flush=True)
    rows=rows[keep]
    obs={k:v[keep] for k,v in obs.items()}
    require(set(TARGETS)<=guide_members, "Guide roster changed")
    return rows, obs


def selected_csr(group, rows, remote):
    """Gather contiguous raw byte segments inside verified, unfiltered HDF5 chunks."""
    offsets = group["indptr"][:]
    pieces = [(int(offsets[r]),int(offsets[r+1])) for r in rows]
    ptr = np.r_[0,np.cumsum([b-a for a,b in pieces])]
    destinations={}
    spans=[]
    for name in ("data","indices"):
        d=group[name]
        require(d.chunks and len(d.chunks)==1 and d.id.get_create_plist().get_nfilters()==0 and d.dtype.itemsize==4,
                "Direct HDF5 chunk access requires four-byte unfiltered values")
        destinations[name]=np.empty(int(ptr[-1]),dtype=d.dtype)
        chunks={}
        for i,(start,end) in enumerate(pieces):
            cur=start
            while cur<end:
                which=cur//d.chunks[0]
                if which not in chunks:
                    info=d.id.get_chunk_info_by_coord((which*d.chunks[0],))
                    require(info.filter_mask==0 and info.byte_offset is not None, "Missing HDF5 chunk")
                    chunks[which]=info.byte_offset
                nxt=min(end,(which+1)*d.chunks[0])
                pos=chunks[which]+(cur%d.chunks[0])*4
                spans.append((pos,pos+4*(nxt-cur),name,int(ptr[i])+cur-start))
                cur=nxt
    # Nearby exact slices are cheaper in one request; ignore the intervening bytes.
    bundles=[]
    for part in sorted(spans):
        if bundles and part[0]-bundles[-1][-1][1] <= 32000 and part[1]-bundles[-1][0][0] <= 1024**2:
            bundles[-1].append(part)
        else:
            bundles.append([part])
    def transfer(bundle):
        low,high=bundle[0][0],bundle[-1][1]
        block=remote.fetch(low,high)
        for a,b,name,k in bundle:
            array=destinations[name]
            array[k:k+(b-a)//4] = np.frombuffer(block,dtype=array.dtype,count=(b-a)//4,offset=a-low)
        return low,high,hashlib.sha256(block).hexdigest()
    print(f"Fetching {len(bundles)} selected CSR ranges",flush=True)
    with ThreadPoolExecutor(8) as pool:
        receipts=list(pool.map(transfer,bundles))
    return ptr,destinations["indices"],destinations["data"],receipts


def contrasts(ptr, indices, counts, donors, labels, groups, targets, n_genes, full_depths):
    require(np.isfinite(counts).all() and np.all(counts>0) and np.array_equal(counts,np.rint(counts)),
            "Ding X has nonpositive/fractional/nonfinite values; count scale unresolved")
    require(len(ptr)==len(labels)+1 and len(donors)==len(labels) and ptr[0]==0 and ptr[-1]==len(counts)==len(indices)
            and np.all(np.diff(ptr)>0) and np.all((indices>=0)&(indices<n_genes)), "Invalid selected CSR")
    require(len(full_depths)==len(labels) and np.isfinite(full_depths).all() and np.all(np.asarray(full_depths)>0),
            "Missing positive full-library denominators")
    sums=np.zeros((len(groups),len(targets)+1,n_genes))
    sizes=np.zeros(sums.shape[:2],int)
    for i,(donor,target) in enumerate(zip(donors,labels)):
        sl=slice(ptr[i],ptr[i+1]); js=indices[sl]; values=counts[sl].astype(float)
        require(len(set(js))==len(js), "Duplicate feature in a selected CSR row")
        gi,ti=groups.index(donor), (len(targets) if target=="non-targeting" else targets.index(target))
        require(full_depths[i]>=values.sum(),"Full-depth total below measured feature counts")
        sums[gi,ti,js] += np.log1p(53912*values/full_depths[i])
        sizes[gi,ti] += 1
    require(np.all(sizes>0), "Empty registered donor/target group")
    averages=sums/sizes[:,:,None]
    return averages[:,:-1]-averages[:,[-1]],sizes[:,:-1],sizes[:,-1]


def main(folder, forecast, cached=False):
    require(hashlib.sha256(forecast.read_bytes()).hexdigest()==FORECAST_SHA, "Frozen forecast differs")
    folder.mkdir(parents=True,exist_ok=True)
    raw=folder/"ding_rg_selected_counts.npz"
    if not cached:
        with urlopen(BASE+"GSE284197_feature_ref.csv.gz",timeout=30) as ref:
            body=ref.read()
        require(hashlib.sha256(body).hexdigest()==GUIDES_SHA,"Guide reference changed")
        (folder/"GSE284197_feature_ref.csv.gz").write_bytes(body)
        reader=csv.DictReader(io.StringIO(gzip.decompress(body).decode("utf-8-sig")))
        guide_members={r["target_gene_name"] for r in reader}-{"Non-Targeting"}
        require(len(guide_members)==44,"Expected 44 targeted genes")
        remote=GeoFile(BASE+"GSE284197_screen.h5ad",SIZE)
        with h5py.File(remote,"r") as f:
            require("raw" not in f and not len(f["layers"]) and list(f["X"].attrs["shape"])==[137317,38593],
                    "Ding dataset shape or layers changed")
            rows,metadata=contrast_design(f,guide_members)
            genes=f["var/_index"].asstr()[:]
            require(len(set(genes))==len(genes)==38593,"Changed gene axis")
            ptr,indices,counts,receipts=selected_csr(f["X"],rows,remote)
        np.savez_compressed(raw,indptr=ptr,indices=indices,counts=counts,source_rows=rows,genes=genes.astype(str),
                            excluded_targets=np.array(sorted(guide_members)),
                            **{k:np.asarray(v).astype(str) if v.dtype.kind=="O" else v for k,v in metadata.items()})
        (folder/"ding_rg_source_ranges.json").write_text(json.dumps(dict(url=remote.url,size=SIZE,last_modified=MODIFIED,
            requested_bytes=sum(b-a for a,b,_ in receipts),ranges=receipts),separators=(",",":"))+"\n")
    with np.load(raw,allow_pickle=False) as held:
        ptr,indices,counts=(held[k] for k in ("indptr","indices","counts"))
        sizes=np.diff(ptr)
        depths=np.add.reduceat(counts.astype(np.float64),ptr[:-1])
        # The authors computed total_counts and n_genes_by_counts before removing mitochondrial genes.
        # Their later filter_cells(step) wrote n_genes on the released, post-removal matrix.
        full_depth=held["total_counts"].astype(float)
        before_genes=held["n_genes_by_counts"].astype(float)
        require(np.array_equal(full_depth,np.rint(full_depth)) and np.array_equal(before_genes,np.rint(before_genes)),
                "Noninteger author count QC")
        require(np.array_equal(sizes,held["n_genes"].astype(float)), "Post-filter detected-gene QC differs")
        omitted=full_depth-depths
        require(np.all(omitted>=before_genes-sizes) and np.all(before_genes>=sizes) and
                np.all((omitted/full_depth)<.15) and not any(g.startswith("MT-") for g in held["genes"]),
                "Residual inconsistent with documented mitochondrial filtering and RNA library totals")
        groups=sorted(set(held["individual"]))
        result,nt,nc=contrasts(ptr,indices,counts,held["individual"],held["target"],groups,TARGETS,len(held["genes"]),full_depth)
        np.savez_compressed(folder/"ding_rg_observed.npz",genes=held["genes"],groups=groups,targets=TARGETS,
                            observed=result,n_treated=nt,n_controls=nc,excluded_targets=held["excluded_targets"])
        print(json.dumps(dict(groups=groups,batches=sorted(set(held["batch_name"])),primary_batch=sorted(set(held["batch"])),
            species=sorted(set(held["species"])),targets=TARGETS,n_treated=nt.tolist(),n_controls=nc.tolist(),
            n_rows=len(depths),nnz=len(counts),min_full_umi=int(min(full_depth)),max_full_umi=int(max(full_depth)),
            omitted_umi_range=[int(min(omitted)),int(max(omitted))],max_omitted_fraction=float(max(omitted/full_depth)),
            matched_post_filter_genes=True)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("frozen_forecast",type=Path)
    p.add_argument("--cached",action="store_true")
    args=p.parse_args()
    main(args.directory,args.frozen_forecast,args.cached)
