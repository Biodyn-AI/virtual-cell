"""Independent neighbor reconstruction, NumPy forward pass and crossed resampling."""
from collections import defaultdict
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit,softmax
from scripts import growth1046 as src
from scripts import growth1046_score as spec
from scripts import systems_growth_recovery_verify as v
from scripts.systems_growth_geometry_verify import historical


def check_graph(frame,growth,ref,packet):
    n = len(growth)
    keys = list(zip(frame['first'],frame.dose_a))
    other = list(zip(frame.second,frame.dose_b))
    swaps = np.asarray([str(a[0])>str(b[0]) for a,b in zip(keys,other)])
    first = frame[['a0','a1','a2']].values.astype(float)
    second = frame[['b0','b1','b2']].values.astype(float)
    first[swaps],second[swaps] = second[swaps],first[swaps]
    aligned = growth.copy()
    aligned[swaps[:n]] = aligned[swaps[:n]].swapaxes(1,2)
    x = np.arcsinh((100.-np.hstack([first,second]))/25.)
    baseline = np.minimum(first[:,:,None],second[:,None,:])
    product = np.minimum(first,100.)[:,:,None]*np.minimum(second,100.)[:,None,:]*.01
    baseline = np.where(baseline>=0.,product,baseline)
    history = np.arcsinh((aligned-baseline[:n]).reshape(n,9)/15.)
    v.near(packet['donor'],np.hstack([x[:n],history]))
    centers = frame.center.values
    np.testing.assert_array_equal(packet['ids'],centers[n:])
    np.testing.assert_array_equal(packet['support'],centers[:n])
    by_pair,by_drug,by_date = [defaultdict(set) for _ in range(3)]
    lines,dates = frame.line.tolist(),frame.date.tolist()
    for i in range(n):
        by_pair[frozenset([keys[i],other[i]])].add(i)
        for k in (keys[i],other[i]):
            by_drug[lines[i],k].add(i)
        by_date[lines[i],dates[i]].add(i)
    for i in range(n,len(frame)):
        singles = by_drug[lines[i],keys[i]]|by_drug[lines[i],other[i]]
        paired = by_pair[frozenset([keys[i],other[i]])]
        assert not singles&paired
        same_pair = {u for u in paired if dates[u]==dates[i]}
        date = by_date[lines[i],dates[i]]
        groups = [same_pair,paired-same_pair,date&singles,singles-date,date-singles]
        for j,g in enumerate(groups):
            assert packet['counts'][i-n,j]==len(g)
            choices = packet['indices'][i-n,j]
            ids = np.asarray(sorted(g,key=lambda u:centers[u]),dtype=int)
            distance = np.square(x[ids]-x[i]).sum(1)
            use = ids[distance.argsort(kind='stable')[:8]]
            assert (choices[:len(use)]==use).all() and (choices[len(use):]==-1).all()
    mu = ref.mean(1)
    query = np.column_stack([x[n:],np.arcsinh((ref-mu[:,None])/5.),
               np.arcsinh((baseline[n:,1,1]-mu)/15.),np.arcsinh((100.-mu)/25.),
               np.log1p(packet['counts'])/3.])
    v.near(packet['query'],query)


def forward(q,donors,present,state,mode):
    def layer(x,key):
        return x@state[key+'.weight'].T+state[key+'.bias']
    def activation(x):
        return x*expit(x)
    n = len(q)
    x = donors[...,:6]
    y = donors[...,6:].copy()
    query = layer(q,'query').reshape(n,5,2,8)
    key = layer(x,'key').reshape(n,5,8,2,8)
    attention = np.einsum('brhd,brthd->brth',query,key)/np.sqrt(8.)
    if mode=='uniform':
        attention.fill(0.)
    attention[~present] = -np.inf
    weights = softmax(np.pad(attention,[(0,0),(0,0),(0,1),(0,0)]),axis=2)[:,:,:8]
    if mode=='permuted':
        size = present.sum(2)
        for slot in range(8):
            ix = np.where(slot+1<size,slot+1,0)
            y[:,:,slot] = donors[np.arange(n)[:,None],np.arange(5),ix,6:]
    flags = np.ones((*present.shape,2))
    if mode=='center':
        y[:,:,:,[0,1,2,3,5,6,7,8]] = 0.
        flags[:,:,:,1] = 0.
    off = dict(hidden=range(5),no_day=[0,2,4],no_drug=[2,3],no_pair=[0,1])
    if mode in off:
        flags[:,off[mode]] = 0.
        y[:,off[mode]] = 0.
    z = activation(layer(np.concatenate([x,y,flags],3),'value.0'))
    values = layer(z,'value.2').reshape(n,5,8,2,8)
    context = np.einsum('brth,brthd->brhd',weights,values).reshape(n,80)
    z = activation(layer(np.column_stack([q,context]),'readout.0'))
    return layer(activation(layer(z,'readout.2')),'readout.4').ravel()


def rebuild(site,phase,refs):
    path = src.OUT/'issued'/(site+('_development' if phase=='development' else '')+'.npz')
    with np.load(path) as z:
        packet = {k:z[k] for k in z.files}
    frame = pd.read_pickle(v.original('nci_unmeasured_issued',site+'_masked.pkl')).set_index('center',drop=False)
    assert frame.loc[frame.newplate,'response'].isna().all()
    with np.load(v.original('nci_unmeasured_issued',phase+'/'+site+'_inputs.npz')) as z:
        a,b = frame.loc[z['training_ids']],frame.loc[z['ids']]
        np.testing.assert_array_equal(z['y'],a.response)
    wells = ['r0','r1','r2','r3','center','r4','r5','r6','r7']
    assert set(a[wells].values.ravel()).isdisjoint(b[wells].values.ravel())
    for cols in [['line','pair'],['experiment','plate']]:
        assert set(map(tuple,a[cols].values)).isdisjoint(map(tuple,b[cols].values))
    with np.load(historical(site,'history')) as f:
        ids = f['ids']
        order = pd.Index(ids[:,1,1]).get_indexer(a.center)
        assert np.all(order>=0)
        np.testing.assert_array_equal(ids[order].reshape(-1,9),a[wells])
        g = f['growth'][order]
        np.testing.assert_array_equal(g[:,1,1],a.response)
    check_graph(pd.concat([a,b],ignore_index=True),g,refs,packet)
    print(site,phase,'edges verified',len(b))
    return packet


def predictions():
    with src.prev.archived('consensus_linked','training.npz') as z:
        blocks = np.split(z['pred'],[23075,46870,58057])
    states = []
    for seed in [1046,2046,3046]:
        with np.load(src.OUT/'issued'/f'weights{seed}.npz') as z:
            assert len(z['trace'])==1200 and np.isfinite(z['trace']).all()
            states.append({k:z[k].astype(float) for k in z.files if k!='trace'})
    checks = {}
    for j,site in enumerate(('FF','FG')):
        rebuild(site,'development',blocks[j])
        ref = blocks[j+2]
        packet = rebuild(site,'held',ref)
        q,indices = packet['query'],packet['indices']
        responses = []
        for begin in range(0,len(q),192):
            chunk = slice(begin,begin+192)
            edges = indices[chunk]
            donors = packet['donor'][edges]
            responses.append(np.column_stack([sum(forward(q[chunk],donors,edges>=0,s,m)
                              for s in states)*(10./3.) for m in src.MODES]))
        raw = np.concatenate(responses)
        p,count = src.prior_packet(site,packet['ids'])
        start = p['timeless1039' if np.median(count)<30 else 'no_plate1039']
        shift = .35*(raw[:,1:]-raw[:,[0]])
        expected = np.column_stack([start,start[:,None]+shift[:,:6],ref.mean(1)+raw[:,7],
                              p['pointwise1039']+shift[:,6],start+shift[:,6]])
        checks[site] = dict(raw=v.near(raw,packet['raw']),values=v.near(expected,packet['values']))
    return checks


def replay(key,r,y,p,summary,prior):
    rec = summary['panels'][key]
    tag = 'experiment' if key.endswith('experiment') else 'date'
    tags,w = v.deletions(r,tag)
    nd = len(tags)
    ctrl = [p[:,i] for i in range(9)]
    names = src.NAMES[:9]
    for i in range(9):
        for j in range(i+1,9):
            ctrl.append((p[:,i]+p[:,j])/2.)
            names.append(names[i]+'+'+names[j])
    e = np.abs(np.column_stack(ctrl)-y[:,None])
    nominee = abs(y-p[:,9])
    fixed = np.abs(p[:,[0,1,2,3,4,5,6,7,8,10,11,12,13]]-y[:,None])-nominee[:,None]
    def blocks():
        yield w
        yield from v.sampling(r,tag,2048)
    losses = np.vstack([block@np.column_stack([e,nominee,abs(y-p[:,10])]) for block in blocks()])
    assert rec['wells']==len(r) and rec['pairs']==len(set(r.pair))
    assert rec['omissions']==len(tags)-1 and rec['draws']==len(losses)-nd
    v.near(rec['mae'],v.pair_average(nominee,r.pair)[0])
    path = key+'.npz'
    later,earlier = prior
    with np.load(v.checked(spec.previous.PREVIOUS/path,earlier['files'][path])) as first:
        labels = first['names'].tolist()
        historical_mae = first['mae']
    with np.load(v.checked(spec.previous.OUT/path,later['files'][path])) as prev:
        ids = [prev['groups'].tolist().index(k) for k in ('all','matched')]
        gains = prev['gains'][:,ids]
        absolute = gains+losses[:,[-1]]
        prior_best = np.minimum(absolute,losses[:,[-1]])
        old_winners = np.where(gains<=0,prev['winners'][:,ids],117737)
        old_labels = labels+prev['names'].tolist()+['crossed1039']
        points = np.r_[historical_mae,prev['mae'],losses[0,-1],losses[0,:45]]
        np.testing.assert_array_equal(prev['omissions'],tags)
    control = losses[:,:45].min(1)
    choices = np.column_stack([np.minimum(prior_best,control[:,None]),prior_best,control])
    minimum = choices-losses[:,[-2]]
    delta = np.vstack([block@fixed for block in blocks()])
    rest = np.vstack([block@fixed for block in v.sampling(r,tag,32768)])
    assert rec['rank']==1+(points<rec['mae']).sum() and rec['fixed_draws']==len(rest)
    with np.load(v.checked(spec.OUT/path,summary['files'][path])) as bank:
        np.testing.assert_array_equal(bank['omissions'],tags)
        np.testing.assert_array_equal(bank['names'],names)
        np.testing.assert_array_equal(bank['groups'],spec.FIELDS+spec.FIXED)
        v.near(bank['mae'],losses[0,:45])
        check = np.column_stack([minimum,delta])
        short_gap = v.near(bank['gains'],check)
        fixed_gap = v.near(bank['fixed_draws'],rest)
        winners = bank['winners']
        for j,k in enumerate(spec.FIELDS+spec.FIXED):
            row = rec['groups'][k]
            gain = check[:,j]
            if j<5:
                ix = winners[:,j]
                prior_row = ix<117738
                if j==4:
                    assert not prior_row.any()
                if j in (2,3):
                    assert prior_row.all()
                if j<4:
                    col = j%2
                    np.testing.assert_array_equal(ix[prior_row],old_winners[prior_row,col])
                    if prior_row.any():
                        v.near(choices[prior_row,j],prior_best[prior_row,col])
                if (~prior_row).any():
                    v.near(choices[~prior_row,j],losses[~prior_row,ix[~prior_row]-117738])
                winner = old_labels[ix[0]] if prior_row[0] else names[ix[0]-117738]
                assert row['winner']==winner
            else:
                assert row['winner']==k
                v.limits(row['fixed_ci'],rest[:,j-5])
            v.near(row['mae'],gain[0]+rec['mae'])
            v.near(row['gain'],gain[0])
            v.near(row['pct'],gain[0]*100./row['mae'])
            v.near(row['worst_deletion'],gain[1:nd].min())
            assert row['negative']==(gain[1:nd]<=0.).sum()
            v.limits(row['ci'],gain[nd:])
        sampled = bank['sampled']
        v.near(sampled[:,:45],losses[:,:45])
        v.near(sampled[:,45],losses[:,-1])
        v.near(sampled[:,-1],losses[:,-2])
        v.near(sampled[:,46:-1]-sampled[:,[-1]],delta[:,10:])
        assert set(rec['screen'])==set(names)
        for j,k in enumerate(names):
            v.near(rec['screen'][k]['mae'],losses[0,j])
            for group,col in [('prior',0),('prior_matched',1)]:
                row = rec['screen'][k][group]
                g = prior_best[:,col]-losses[:,j]
                v.near(row['gain'],g[0])
                v.near(row['worst_deletion'],g[1:nd].min())
                assert row['negative']==(g[1:nd]<=0.).sum()
                v.limits(row['ci'],g[nd:])
        report = dict(gains=short_gap,fixed=fixed_gap)
    print(key,report,flush=True)
    return report


def main(pin,score_pin):
    prior = spec.locked(pin)
    summary = json.loads(v.checked(spec.OUT/'summary.json',score_pin).read_text())
    assert summary['issued']==pin and summary['prior']==spec.SCORES
    check = predictions()
    panels = {}
    for site in ('FF','FG'):
        r = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
        with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        with np.load(src.OUT/'issued'/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            previous,_ = src.prior_packet(site,r.center)
            p = np.column_stack([z['values']]+[previous[k] for k in spec.HISTORY])
        n = r.pair.map(r.groupby('pair').line.nunique()).to_numpy()
        for view,mask in [('date',n>0),('experiment',n>0),('single',n==1),('multiple',n>1)]:
            key = site+'_'+view
            panels[key] = replay(key,r[mask],y[mask],p[mask],summary,prior)
    for view,items in summary['passed'].items():
        for k,passed in items.items():
            rows = [summary['panels'][s+'_'+view]['groups'][k] for s in ('FF','FG')]
            assert passed==all(r['negative']==0 and r['ci']['0.975'][0]>0 for r in rows)
    src.prev.write(spec.OUT/'verified.json',dict(study=1046,issued=pin,scores=score_pin,fits=check,panels=panels))


if __name__=='__main__':
    main(*sys.argv[1:])
