"""Select the five-input historical counts and audit specimen and source coverage."""
import hashlib
import numpy as np
from numpy.lib import format

MARKERS={'x':['CD3','CD25','CD27','CD127','CD279'],'y':['CD4','CD8','CD14','CD19','CD56','CD45RA']}

def selected_counts(packet,field,n,keep):
    """Treat interleaved excluded records as opaque bytes, even in the signed historical inputs."""
    if field not in MARKERS or (keep.dtype.kind not in 'iu' or keep.ndim!=1 or not keep.size
            or keep[0]<0 or keep[-1]>=n or np.any(keep[1:]<=keep[:-1])):
        raise ValueError('Require a known field and sorted, distinct eligible blocks')
    columns=(0,1,2,4,5) if field=='x' else (0,1,2,3,4,5)
    with packet.zip.open(field+'.npy') as stream:
        if format.read_magic(stream)!=(1,0):
            raise ValueError('Unexpected NPY version')
        shape,fortran,dtype=format.read_array_header_1_0(stream)
        if shape!=(n,256,6) or fortran or dtype.kind!='i' or dtype.itemsize!=8:
            raise ValueError('Unexpected training archive layout')
        blob=stream.read()
    if len(blob)!=n*256*6*8:
        raise ValueError('Partial training archive')
    # A byte view on complete 6-channel rows. Construct the permitted numeric columns only.
    counts=np.empty((len(keep),256,len(columns)),dtype=dtype)
    for k,j in enumerate(columns):
        column=np.ndarray((n,256),dtype=dtype,buffer=blob,offset=j*8,strides=(256*48,48))
        counts[:,:,k]=column[keep]
    if counts.min()<0:
        raise ValueError('Invalid count in selected records')
    return counts

def mapping(names,owners,first,sites,idx,weights):
    labels=np.array(['S'+hashlib.sha256(('study372/'+s).encode()).hexdigest()[:20] for s in names[first]])
    if len(set(labels))!=len(first):
        raise ValueError('Nonunique assigned aliases')
    local=np.full(len(names),-1,dtype=np.int64)
    local[first]=np.arange(len(first))
    owner=local[owners[idx]]
    if np.any(owner<0) or not np.array_equal(owner[:len(first)],np.arange(len(first))):
        raise ValueError('Unexpected retained owner mapping')
    counts=np.bincount(owner)
    number=np.zeros(len(owner),dtype=np.int64)
    number[len(first):]=np.concatenate([np.arange(1,n) for n in counts])
    return dict(name=labels[owner],source=sites,weights=weights,owners=owner,names=labels,
                mass=np.bincount(owner,weights),original_owner=first,original_block=idx,
                block_number=number)

def summarize(fields,x,site):
    take=fields['source']==site
    counts=np.bincount(fields['owners'][take])
    counts=counts[counts>0]
    zeros=~np.any(x[take]>0,axis=2)
    return dict(source=site,blocks=int(take.sum()),cells=int(zeros.size),visible_zeros=int(zeros.sum()),
                zero_fraction=float(zeros.mean()),first_block_zeros=int((zeros[fields['block_number'][take]==0]).sum()),
                min_blocks=int(counts.min()),max_blocks=int(counts.max()),
                **{'at_least_'+str(n):int((counts>=n).sum()) for n in (1,2,3,4,8)},
                mass=float(fields['weights'][take].sum()))

def duplicated(x,y,owners,sites):
    """Exact byte comparisons on all permitted counts. Profile identity cannot prove barcode identity."""
    full=np.concatenate((x,y),axis=2)
    a=np.ascontiguousarray(full).view(np.dtype((np.void,11*full.itemsize))).reshape(-1,256)
    n=len(owners)
    def repeated(matrix):
        return n-len(set(hashlib.sha256(row.tobytes()).digest() for row in matrix))
    ordered=repeated(a)
    bags=repeated(np.sort(a,axis=1))
    _,first,reverse,count=np.unique(a.ravel(),return_index=True,return_inverse=True,return_counts=True)
    reverse=reverse.ravel()
    high=(full.reshape(-1,11)[first]>0).sum(axis=1)>=8
    # A profile with fewer distinct (profile,owner) pairs than rows has within-owner repeats.
    row_owners=np.repeat(owners,256)
    stride=max(owners)+1
    combos=np.unique(reverse*stride+row_owners)
    n_owners=np.bincount(combos//stride,minlength=len(count))
    source_code=np.unique(sites,return_inverse=True)[1]
    row_sources=np.repeat(source_code,256)
    stride=max(source_code)+1
    n_sources=np.bincount(np.unique(reverse*stride+row_sources)//stride,minlength=len(count))
    checks=dict(duplicate_ordered_blocks=ordered,duplicate_block_bags=bags,
                extra_identical_rows=int((count-1).sum()),rows_in_duplicated_profiles=int(count[count>1].sum()),
                distinct_profiles=len(count),maximum_profile_multiplicity=int(count.max()))
    for name,mask in [('within_owner',count>n_owners),('across_owner',n_owners>1),('across_source',n_sources>1)]:
        checks[name+'_profiles']=int(mask.sum())
        checks[name+'_rows']=int(count[mask].sum())
        checks['high_'+name+'_profiles']=int((mask&high).sum())
    return checks
