"""Stream the raw, grid-projected and screen-projected quartile viability contest.

Rows supplied to score must already have been aligned and checked by the issuer.
The ordered bank reserves its final entry for the unmodified nominee.
"""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtri

PREFIXES=('', 'projected_', 'screened_')
TAILS=[.003125,.0125,.025,.975,.9875,.996875]
LEVELS=['99_375','97_5','95']


def classify(x):
    if not len(x) or x.shape!=(len(x),2,3) or not np.isfinite(x).all():
        raise ValueError('Complete six-reading screen required')
    above=np.count_nonzero(x>100.)
    if 100*above>=x.size:
        return 1.
    return 0. if above==0 and 100*np.count_nonzero(x==100.)>=x.size else .5


def field(names):
    return list(names)+[tag+a+'+'+b for tag in ('','25:','75:') for a,b in combinations(names,2)]


def versions(keys):
    return [prefix+key for prefix in PREFIXES for key in keys]


def losses(bank,raw,x,y,scope,block):
    """Expand only a small block of mixtures. Never store the full field of grids."""
    limit=np.where(x.max((1,2))==100.,100.,np.inf)[:,None,None]
    for start in range(0,len(raw),block):
        part=raw[start:start+block]
        forecasts=np.empty((len(part),len(y),3,3))
        for dest,key in zip(forecasts,part,strict=True):
            if key in bank:
                dest[:]=bank[key]
            else:
                tag,pair=key.split(':') if ':' in key else ('50',key)
                first,second=pair.split('+')
                np.subtract(bank[first],bank[second],out=dest)
                dest*=int(tag)/100.
                dest+=bank[second]
        scratch=np.empty_like(forecasts)
        grid=np.empty((3*len(part),len(y)))
        for i,cap in enumerate((None,limit,100. if scope==0. else np.inf)):
            if cap is None:
                np.subtract(forecasts,y,out=scratch)
            else:
                np.clip(forecasts,0.,cap,out=scratch)
                scratch-=y
            np.abs(scratch,out=scratch)
            grid[i*len(part):(i+1)*len(part)]=scratch.mean(axis=(2,3))
        if not np.isfinite(grid).all():
            raise ValueError('Nonfinite absolute error')
        cols=np.concatenate([np.arange(start,start+len(part))+j*len(raw) for j in range(3)])
        yield cols,grid


def encoded(values,n):
    if values is None:
        raise ValueError('Missing grouping column')
    x=np.asarray(values)
    if x.shape!=(n,) or x.dtype.kind not in 'USiu':
        raise ValueError('One text or integer grouping key per matrix required')
    return np.unique(x,return_inverse=True)


class Sampling:
    """Factor crossed weights as pair × origin, using the same drug draw for both axes."""
    def __init__(self,pair,mode,origin,drug,plate,draws,seed):
        n=len(pair)
        keys,p=encoded(pair,n)
        count=np.bincount(p)
        k=len(keys)
        if k<2 or draws<2:
            raise ValueError('At least two pairs and two attempted draws required')
        self.pair=p
        self.keys=keys
        self.count=count
        self.mass=1./count[p]
        self.means=csr_matrix((self.mass,(p,np.arange(n))),shape=(k,n))
        self.mode=mode
        rng=np.random.default_rng(seed)
        def draw(m,size):
            return rng.multinomial(size,np.full(size,1./size),size=m)
        if mode=='historical':
            # Small, original 317/319 double-precision replay only.
            if n*draws>40000000:
                raise ValueError('Use the factorized crossed design for large panels')
            _,o=encoded(origin,n)
            _,z=encoded(plate,n)
            self.weights=np.empty((draws,n))
            for i in range(0,draws,40):
                m=min(draws-i,40)
                freq=draw(m,k)[:,p]*draw(m,o.max()+1)[:,o]*draw(m,z.max()+1)[:,z]
                self.weights[i:i+m]=freq*self.mass
            self.total=self.weights.sum(1)
        elif mode in ('pair','crossed'):
            crossed=mode=='crossed'
            if crossed:
                origins,o=encoded(origin,n)
                drugs=np.asarray(drug)
                if drugs.shape!=(n,2) or drugs.dtype.kind not in 'USiu':
                    raise ValueError('Two common-namespace drug keys per row required')
                compounds=np.unique(drugs)
                ordered=np.sort(np.searchsorted(compounds,drugs),axis=1)
                endpoints=ordered[np.unique(p,return_index=True)[1]]
                if (not np.array_equal(endpoints[p],ordered) or (endpoints[:,0]==endpoints[:,1]).any()
                        or len(np.unique(endpoints,axis=0))!=k):
                    raise ValueError('Require a bijection of pair keys to unordered distinct drugs')
                r=len(origins)
                self.by_origin=csr_matrix((self.mass,(p*r+o,np.arange(n))),shape=(k*r,n))
                self.origin=np.empty((draws,r))
            self.weights=np.empty((draws,k))
            for i in range(0,draws,40):
                m=min(draws-i,40)
                freq=draw(m,k)
                if crossed:
                    self.origin[i:i+m]=draw(m,r)
                    d=draw(m,len(compounds))
                    freq*=d[:,endpoints[:,0]]*d[:,endpoints[:,1]]
                self.weights[i:i+m]=freq
            self.total=self._sums(np.ones((n,1)))[:,0]
        else:
            raise ValueError('Unknown sampling mode')
        self.keep=self.total>0.
        if self.keep.sum()<2:
            raise ValueError('Too few nonempty draws')

    def _sums(self,loss):
        if self.mode=='historical':
            return self.weights@loss
        if self.mode=='pair':
            return self.weights@(self.means@loss)
        # Within each origin collapse repeated grids of one pair first. This
        # product uses draws × pairs, never draws × all grid appearances.
        k,r,b=len(self.keys),self.origin.shape[1],loss.shape[1]
        grouped=(self.by_origin@loss).reshape(k,r*b)
        out=np.empty((len(self.weights),b))
        for i in range(0,len(out),512):
            part=self.weights[i:i+512]@grouped
            out[i:i+512]=np.einsum('ij,ijk->ik',self.origin[i:i+512],part.reshape(-1,r,b))
        return out

    def apply(self,loss):
        estimates=self._sums(loss)
        return (estimates[self.keep]/self.total[self.keep,None]).T.copy()


class Deletes:
    """Remove matrices touched by each key, renormalizing every surviving pair."""
    def __init__(self,sampling,groups):
        n=len(sampling.pair)
        self.names=[]
        self.remaining=[]
        row_i,row_j,row_values=[],[],[]
        pair_i,pair_j,pair_values=[],[],[]
        k=len(sampling.keys)
        for label,entries in groups.items():
            if len(entries)!=n:
                raise ValueError('Omission keys do not align')
            members={}
            for i,keys in enumerate(entries):
                if isinstance(keys,(str,int,np.integer)):
                    keys=[keys]
                for key in set(map(str,keys)):
                    members.setdefault(key,[]).append(i)
            for key,ids in sorted(members.items()):
                j=len(self.names)
                a,idx,dropped=np.unique(sampling.pair[ids],return_inverse=True,return_counts=True)
                sizes=sampling.count[a]
                remaining=k-np.sum(sizes==dropped)
                if remaining==0:
                    continue
                new=np.divide(1.,sizes-dropped,out=np.zeros(len(a)),where=sizes!=dropped)
                self.names.append((label,key))
                self.remaining.append(remaining)
                # Delta from the original sum of pair means. Each affected
                # pair gets its new denominator, then removed rows contribute zero.
                pair_i.append(np.full(len(a),j))
                pair_j.append(a)
                pair_values.append(new-1./sizes)
                row_i.append(np.full(len(ids),j))
                row_j.append(ids)
                row_values.append(-new[idx])
        self.remaining=np.array(self.remaining)
        self.counts=sampling.count[:,None]
        def matrix(values,i,j,width):
            m=csr_matrix((np.concatenate(values),(np.concatenate(i),np.concatenate(j))),
                         shape=(len(self.names),width))
            m.eliminate_zeros()
            return m
        self.by_pair=matrix(pair_values,pair_i,pair_j,k)
        self.by_row=matrix(row_values,row_i,row_j,n)

    def apply(self,loss,means):
        return (np.ascontiguousarray(means.T).sum(1)+self.by_pair@(means*self.counts)
                +self.by_row@loss)/self.remaining[:,None]


def intervals(samples,candidate):
    delta=samples-candidate
    ratios=np.divide(100*delta,samples,out=np.zeros_like(delta),where=samples>0.)
    found={}
    for suffix,values in [('',delta),('_pct',ratios)]:
        bounds=np.quantile(values,TAILS,axis=1,overwrite_input=True)
        for i,name in enumerate(LEVELS):
            for side,v in [('lower',bounds[i]),('upper',bounds[-1-i])]:
                if suffix:
                    v[samples.min(1)<=0.]=np.nan
                found[side+suffix+'_'+name]=v
    return found


def point(nominee,rival):
    diff=float(rival-nominee)
    return dict(loss=float(nominee),rival_loss=float(rival),gain=diff,
                percent=100*diff/float(rival) if rival>0. else None)


def stress_update(store,count,means,candidate,ids):
    """For each rival delete its k largest gains. Minimize over all rivals."""
    if not count:
        return
    for margin in (0,2,5):
        d=(1.-margin/100.)*means-candidate[:,None]
        decreasing=np.argsort(-d,axis=0,kind='stable')
        subtotal=d.sum(0)
        for k in range(count+1):
            if k:
                subtotal-=d[decreasing[k-1],np.arange(len(ids))]
            j=int(subtotal.argmin())
            key=(k,margin)
            value=float(subtotal[j]/(len(d)-k))
            if key not in store or (value,ids[j])<store[key][:2]:
                store[key]=(value,int(ids[j]),decreasing[:k,j].copy())


def unique_rows(grid):
    # Reuse exact duplicates within a block only. Keep the first field index,
    # verify hash collisions byte for byte and still report every variant.
    lookup={}
    first=[]
    codes=[]
    for j,row in enumerate(grid):
        value=row.tobytes()
        if value not in lookup:
            lookup[value]=len(first)
            first.append(j)
        codes.append(lookup[value])
    return np.array(first),np.array(codes)


def score(bank,mono,target,pair,*,protocol,mode='pair',origin=None,drug=None,plate=None,
          contacts=None,mask=None,subsets=None,draws=32768,seed=20261207,block=32,max_drop=0):
    """Yield JSON-friendly fixed, reselected, full-field deletion and stress reports.

    Inputs include the entire anonymous screen. Optional mask is applied only
    after the single-agent scope decision. Clusters also follow full input order.
    """
    x=np.asarray(mono,float)
    y=np.asarray(target,float)
    scope=classify(x)
    n=len(x)
    keys=list(bank)
    if (len(keys)<2 or any(not isinstance(k,str) or not k or '+' in k or ':' in k for k in keys)
            or block<1 or protocol<1 or y.shape!=(n,3,3) or not np.isfinite(y).all()):
        raise ValueError('Require a named prediction bank, protocol and aligned complete targets')
    bank={k:np.asarray(v,float) for k,v in bank.items()}
    if any(v.shape!=y.shape or not np.isfinite(v).all() for v in bank.values()):
        raise ValueError('Missing or nonfinite grid forecasts')
    raw=field(keys[:-1])
    labels=versions(raw)
    if len(set(labels+[keys[-1]]))!=len(labels)+1:
        raise ValueError('Duplicate method labels after expansion')
    if mask is None:
        mask=np.ones(n,bool)
    mask=np.asarray(mask)
    if mask.dtype!=bool or mask.shape!=(n,) or not mask.any():
        raise ValueError('Need a nonempty Boolean selection')
    def select(v):
        if v is None:
            return None
        if len(v)!=n:
            raise ValueError('Group length differs from screen')
        return np.asarray(v)[mask]
    pair,origin,drug,plate=map(select,[pair,origin,drug,plate])
    if not mask.all():
        x,y=x[mask],y[mask]
        bank={k:v[mask] for k,v in bank.items()}
    sample=Sampling(pair,mode,origin,drug,plate,draws,seed)
    if not 0<=max_drop<len(sample.keys):
        raise ValueError('Stress deletion must retain at least one pair')
    grouping={'pair':pair}
    for key,value in [('origin',origin),('drug',drug),('plate',plate)]:
        if value is not None:
            grouping[key]=value
    for key,rows in (contacts or {}).items():
        if key in grouping or len(rows)!=n:
            raise ValueError('Use distinct names and full-length contact lists')
        grouping[key]=[rows[i] for i in np.flatnonzero(mask)]
    delete=Deletes(sample,grouping)
    idx={k:i for i,k in enumerate(labels)}
    groups={'field':np.arange(len(labels))}
    for name,members in (subsets or {}).items():
        if (name=='field' or not len(members) or len(set(members))!=len(members)
                or not set(members)<=set(labels)):
            raise ValueError('Need nonempty unique rival subsets')
        groups[name]=np.array([idx[k] for k in members])
    membership={k:np.isin(np.arange(len(labels)),ids) for k,ids in groups.items()}
    nominee=keys[-1]
    own=np.abs(bank[nominee]-y).mean(axis=(1,2))
    own_pair=sample.means@own
    own_avg=own_pair.mean()
    own_boot=sample.apply(own[:,None])[0]
    own_drop=delete.apply(own[:,None],own_pair[:,None])[:,0]
    best={k:np.full(len(own_boot),np.inf) for k in groups}
    best_drop=np.full(len(own_drop),np.inf)
    drop_index=np.full(len(own_drop),len(labels))
    alpha=.05/(protocol*(protocol+1))
    serial=-ndtri(alpha)
    statistics={k:np.empty(len(labels)) for k in ['loss','serial']}
    stress={}
    expanded=0
    for cols,grid in losses(bank,raw,x,y,scope,block):
        first,codes=unique_rows(grid)
        compact=grid[first].T
        ids=cols[first]
        means=sample.means@compact
        # Match the nominee's reduction order and prevent BLAS vector versus
        # matrix roundoff from turning an exact tie into a spurious gain.
        identical=np.flatnonzero(np.all(compact==own[:,None],axis=0))
        point_loss=np.ascontiguousarray(means.T).mean(1)
        point_loss[identical]=own_avg
        statistics['loss'][cols]=point_loss[codes]
        simulated=sample.apply(compact)
        simulated[identical]=own_boot
        expanded+=len(first)
        for name,select_group in membership.items():
            active=select_group[cols]
            if active.any():
                values=simulated if active.all() else simulated[np.unique(codes[active])]
                np.minimum(best[name],values.min(0),out=best[name])
        dropped=delete.apply(compact,means)
        dropped[:,identical]=own_drop[:,None]
        winners=dropped.argmin(1)
        challenger=dropped[np.arange(len(winners)),winners]
        improve=(challenger<best_drop)|((challenger==best_drop)&(ids[winners]<drop_index))
        best_drop[improve],drop_index[improve]=challenger[improve],ids[winners[improve]]
        stress_update(stress,max_drop,means,own_pair,ids)
        sigma=(simulated-own_boot).std(axis=1,ddof=1)
        statistics['serial'][cols]=(point_loss-own_avg-serial*sigma)[codes]
        for k,v in intervals(simulated,own_boot).items():
            if k not in statistics:
                statistics[k]=np.empty(len(labels))
            statistics[k][cols]=v[codes]
    base=statistics.pop('loss')
    bounds=statistics.pop('serial')
    def values(columns,j):
        return {k:float(v[j]) if np.isfinite(v[j]) else None for k,v in columns.items()}
    fixed={name:dict(**point(own_avg,base[j]),serial_normal_lower=float(bounds[j]),
                     **values(statistics,j)) for j,name in enumerate(labels)}
    tests={}
    for name,indices in groups.items():
        winning=indices[base[indices].argmin()]
        item=dict(nominee=nominee,winner=labels[winning],competitors=len(indices),
                  rank=1+int(np.sum(base[indices]<own_avg)),**point(own_avg,base[winning]),
                  serial_normal_lower=float(bounds[indices].min()),
                  **values(intervals(best[name][None,:],own_boot),0))
        for m in (0,2,5):
            item['above_'+str(m)]=item['percent'] is not None and item['percent']>m
            lower=item['lower_pct_97_5']
            item['lower_97_5_above_'+str(m)]=lower is not None and lower>m
        tests[name]=item
    omissions={}
    for i,(name,key) in enumerate(delete.names):
        omissions.setdefault(name,{})[key]=dict(winner=labels[drop_index[i]],
                 pairs=int(delete.remaining[i]),**point(own_drop[i],best_drop[i]))
    worst={}
    for (count,margin),(gain,j,dropped) in stress.items():
        worst.setdefault(str(count),{})[str(margin)]=dict(gain=gain,winner=labels[j],
                dropped=[str(s) for s in sample.keys[dropped]],remaining=len(sample.keys)-count)
    return dict(protocol=protocol,alpha=alpha,mode=mode,seed=seed,scope=scope,rows=len(x),
                pairs=len(sample.keys),attempted=draws,valid=len(own_boot),block=block,
                evaluated_columns=expanded,tests=tests,fixed=fixed,omissions=omissions,stress=worst)
