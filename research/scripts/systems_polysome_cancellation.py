"""Study 849. Post hoc diagnostic accounting on checked 843 panels, no refitting."""
import json
from pathlib import Path

import numpy as np

from scripts import systems_polysome_crosscheck as audit


PLAN = '9f82e00e0eaced7d1b26b73b7691e78cb537389144a41c2d4c1fcd2ce20a2d84'
CHECKER = '77f9000fa10955c5830a6ffd6ba961b67540d7ffc5e2fed2918f458fb29589ae'
SUMMARY = '0edb531919d25e1738750f5129f1a8f647ffd355d62807129acf8125c87e672a'
LOCK = '2ba9f611ce46e12130b8ab26917de34ef50312370ea6779d8686e08536fd01d4'
EXTERNAL = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-polysome-external')
DRAWS = 16384


class Blocks:
    """The first row is the original sample, then paired whole-chromosome draws."""
    def __init__(self,chrom,draws):
        names,self.index,counts = np.unique(chrom,return_inverse=True,return_counts=True)
        n = len(names)
        rng = np.random.default_rng(849)
        self.weights = np.vstack([np.ones(n,int),rng.multinomial(n,np.full(n,1./n),size=draws)])
        self.size = self.weights@counts

    def mean(self,x):
        sums = np.bincount(self.index,weights=x)
        return (self.weights@sums)/self.size

    def median_abs(self,x):
        """Find the two middle ranks via chromosome prefixes, keeping zeros and ties."""
        order = np.argsort(x)
        z = x[order]
        pos = np.arange(1,len(x)+1),self.index[order]
        counts = np.zeros((len(z)+1,self.weights.shape[1]),np.int32)
        sums = np.zeros(counts.shape)
        counts[pos],sums[pos] = 1,z
        np.cumsum(counts,axis=0,out=counts)
        np.cumsum(sums,axis=0,out=sums)

        def weighted(prefix,rows):
            return np.einsum('ij,ij->i',self.weights,prefix[rows])

        def locate(rank):
            # Last prefix with at most "rank" members, allowing absent chromosomes.
            low,high = np.zeros_like(rank),np.full_like(rank,len(z))
            for _ in range(len(z).bit_length()):
                mid = (low+high)//2
                before = weighted(counts,mid)<=rank
                low,high = np.where(before,mid,low),np.where(before,high,mid)
            return low

        left = locate((self.size-1)//2)
        centers = (z[left]+z[locate(self.size//2)])/2.
        # Sum deviations on each side, splitting through the lower middle rank.
        below = weighted(counts,left+1)
        below_sum = weighted(sums,left+1)
        deviation = self.weights@sums[-1]-2*below_sum+centers*(2*below-self.size)
        return centers,deviation/self.size


def ratio(num,den):
    return np.divide(num,den,out=np.full(len(num),np.nan),where=den>0)


def summary(x):
    point = float(x[0]) if np.isfinite(x[0]) else None
    low,high = None,None
    if np.isfinite(x).all():
        low,high = map(float,np.percentile(x[1:],[.625,99.375]))
    return dict(estimate=point,lower=low,upper=high)


def observed(b,t,p):
    """Same-index or per-gene averaged changes. Retained movement is an identity."""
    out = {}
    for key,x in [('T',t),('P',p),('R',p-t)]:
        out[key+'_mean'] = b.mean(x)
        out[key+'_abs'] = b.mean(abs(x))
        out[key+'_zero'] = b.mean(x==0)
        out[key+'_median'],out[key+'_spread'] = b.median_abs(x)
    shared = np.where(t*p>0,np.minimum(abs(t),abs(p)),0.)
    audit.close(2*b.mean(shared),out['T_abs']+out['P_abs']-out['R_abs'],'common magnitude')
    out['retained'] = ratio(b.mean(shared),out['T_abs'])
    out['lost'] = ratio(b.mean(abs(t)-shared),out['T_abs'])
    return out


def moments(b,t,p,u,y):
    """u and y omit the current index. Center each index separately over genes."""
    def cov(x,z):
        return b.mean(x*z)-b.mean(x)*b.mean(z)

    def corr(x,z):
        return ratio(cov(x,z),np.sqrt(np.maximum(cov(x,x),0)*np.maximum(cov(z,z),0)))

    out = dict(product=b.mean(t*y),location_product=b.mean(t)*b.mean(y),
               same_TR=cov(t,p-t),cross_TT=cov(t,u),cross_TP=cov(t,y),cross_TR=cov(t,y-u),
               corr_TT=corr(t,u),corr_TP=corr(t,y),corr_PP=corr(p,y))
    audit.close(out['location_product']+out['cross_TP'],out['product'],'location and gene terms')
    audit.close(out['cross_TP']-out['cross_TT'],out['cross_TR'],'disjoint redistribution')
    return out


def transfer(values):
    return ratio(values['cross_TP'],values['cross_TT'])


def penalties(b,h,y):
    """Two independent partitions of the frozen nominee's excess loss against zero."""
    residual = h-y
    opposite,zero,same = h*y<0,y==0,h*y>0
    delta = abs(residual)-abs(y)
    out = dict(opposite_cost=b.mean(abs(h)*opposite),zero_cost=b.mean(abs(h)*zero),
               overshoot_cost=b.mean(np.maximum(abs(h)-2*abs(y),0)*same),
               savings=b.mean(np.maximum(-delta,0)*same),excess=b.mean(delta),
               opposite=b.mean(opposite),zero_target=b.mean(zero),same=b.mean(same),
               zero_prediction_only=b.mean((h==0)&~zero),H_abs=b.mean(abs(h)),
               Y_abs=b.mean(abs(y)),residual_abs=b.mean(abs(residual)))
    audit.close(out['opposite_cost']+out['zero_cost']+out['overshoot_cost']-out['savings'],
                out['excess'],'directional decomposition')
    out['H_median'],_ = b.median_abs(h)
    out['Y_median'],target_spread = b.median_abs(y)
    out['residual_median'],error_spread = b.median_abs(residual)
    out['spread'] = error_spread-target_spread
    out['location'] = (out['residual_abs']-error_spread)-(out['Y_abs']-target_spread)
    out['location_minus_spread'] = out['location']-out['spread']
    audit.close(out['location']+out['spread'],out['excess'],'location decomposition')
    return out


def panel(raw,h,labels,saved,chrom,q,start,draws=DRAWS):
    groups = audit.folds(chrom)
    t,p = [audit.change(raw[:,:,i],groups,q) for i in (0,1)]
    u,y = audit.complement(t),audit.complement(p)
    order = np.unique(chrom)
    audit.require(list(order)==saved['chromosomes'],'chromosome order')
    sums = np.asarray(saved['rotation_sums'])
    for name,loss in [('zero',abs(y)),(audit.NOMINEE,abs(h-y))]:
        totals = np.stack([loss[chrom==c].sum(0) for c in order],axis=1)
        audit.close(totals,sums[:,:,labels.index(name)],name+' rotation sums')
        audit.close(loss.mean(),saved['mae'][name],name+' MAE')

    b = Blocks(chrom,draws)
    indices = []
    for k in range(t.shape[1]):
        values = observed(b,t[:,k],p[:,k])
        values.update(moments(b,t[:,k],p[:,k],u[:,k],y[:,k]))
        values.update(penalties(b,h[:,k],y[:,k]))
        indices.append(values)
    averaged = {key:np.mean([row[key] for row in indices],axis=0) for key in indices[0]}
    for row in [averaged,*indices]:
        row['transfer'] = transfer(row)
    gene_means = observed(b,t.mean(1),p.mean(1))

    def describe(row):
        return {key:summary(v) for key,v in row.items()}

    return dict(genes=len(chrom),chromosomes=len(order),q=q,averaged=describe(averaged),
                gene_means=describe(gene_means),
                indices={str(i):describe(row) for i,row in enumerate(indices,start)})


def group_panels(group,pins):
    audit.require(pins['study']==844 and pins['group']==group and pins['verified'] is True
                  and pins['lock']==LOCK,'844 verification')
    root,predictions,destination = [EXTERNAL/path/group for path in ('acquisition','forecasts','evaluation')]
    specs = audit.registration(group,audit.REPO/'results/systems_polysome_external_lock.json',LOCK)
    released = audit.document(root/'issued.json',pins['acquisition'])
    issued = audit.document(predictions/'issued.json',pins['forecasts'])
    report = audit.document(destination/'scores.json',pins['scores'])
    audit.require(all(x['group']==group and x['lock']==LOCK and x['study']==study
                      for x,study in ((released,838),(issued,840),(report,841)))
                  and released['synthetic'] is issued['synthetic'] is False
                  and issued['acquisition']==pins['acquisition']==report['acquisition']
                  and issued['labels']==report['labels'] and report['forecasts']==pins['forecasts']
                  and issued['nominee']==audit.NOMINEE==report['nominee']
                  and set(report['panels'])==audit.panel_keys(group),'authenticated receipts')
    labels = issued['labels']
    names,_,_ = audit.roster(labels)
    audit.require(names==report['names'],'ordered score columns')
    audit.sources(group,LOCK,specs,released['sources'])
    raw,forecasts,chrom = audit.load_members(group,root,predictions,released,issued)
    out = {}
    for (site,q),x in forecasts.items():
        key = f'{site}_polysome_{q}'
        h = x[:,:,labels.index(audit.NOMINEE)]
        out[key] = panel(raw[site],h,labels,report['panels'][key],chrom,q,2 if site=='NCI' else 1)
        audit.require(audit.sha(predictions/(key+'.npy'))==issued['files'][key+'.npy'],'changed forecasts')
    return out


def run():
    audit.require(audit.sha(Path(audit.__file__))==CHECKER and
                  audit.sha(audit.REPO/'docs/repeat_systems_polysome_cancellation_plan.md')==PLAN,'protocol')
    checks = audit.document(audit.REPO/'results/systems_polysome_external_summary.json',SUMMARY)['checks']
    audit.require(set(checks)==set(audit.SITES),'group roster')
    panels = {group:group_panels(group,checks[group]) for group in audit.SITES}
    return dict(study=849,post_hoc=True,summary=SUMMARY,lock=LOCK,plan=PLAN,checker=CHECKER,
                program=audit.sha(Path(__file__)),nominee=audit.NOMINEE,draws=DRAWS,seed=849,
                conditional_coverage=.9875,panels=panels)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,allow_nan=False,indent=2))
