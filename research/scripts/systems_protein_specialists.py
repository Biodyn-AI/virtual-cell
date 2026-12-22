"""997. Learn which protein and cell contexts need a change of prediction rule."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from scripts import systems_protein_orderflow as parent
from scripts.five_expected_rank_run import checked, check, read, write

source,prior,base,save = parent.source,parent.prior,parent.base,parent.save
ROOT = prior.BASE/'2026-12-19-systems-protein-orderflow'
PLAN = '84661c36740335efdaf31ed56dc1eca1d694730aea829fda6587ed6d81c96676'
ISSUE = 'b46a21bab5acb0784e54f1aa074ff1c3460172889b4917fd2b4401fd0c4df148'
CACHE = parent.CACHE
MODES = ('joint','marker','no_marker','no_profile','no_errors','no_state','displaced','additive','weak','strong')
NAMES = ['specialists997']+['specialists997/'+k for k in MODES[1:]]
REQUIRED = ['full','previous','orderflow991',*[NAMES[j] for j in (1,4,5,6,7)]]
FAMILIES = [[93,96],[192,188,194],[204,203,198],[214,213,207],[183,176,177],[143,60,132]]


def program(root):
    checked(prior.REPO/'docs/systems_protein_specialists_plan.md',PLAN)
    return parent.program(root)


def measure(x,y,masked):
    """The only responses here are the permitted 128 paired examples."""
    check(x.shape==(128,5) and y.shape==masked.shape==(128,6),'Example alignment')
    log = np.log1p(y.astype(float))
    ties = np.array([sum(np.unique(a,return_counts=True)[1]**2)/128**2 for a in y.T])
    u = (rankdata(np.hstack((x,y)),axis=0)-64.5)/128
    p = masked-.5
    e = ((rankdata(y.reshape(4,32,6),axis=1)-16.5)/31).reshape(128,6)-p
    return np.column_stack((log.mean(0),log.std(0),(y==0).mean(0),ties,12*u[:,5:].T@u/128,
                            12*(p*p).mean(0),12*(e*e).mean(0),12*e.T@p/128))


def build(root,lock):
    directory = parent.parent.ROOT/'masked'
    cache = read(checked(directory/'issued.json',CACHE))
    check(cache['study']==973,'Masked references')
    out = root/'profiles'
    out.mkdir()
    files = {}
    for site,people in source.site_map().items():
        name = site+'.npz'
        with np.load(checked(directory/name,cache['files'][name])) as f:
            hidden,ids,ends = f['masked'][0],f['ids'],f['ends']
        values = []
        for (person,pin),p,cells in zip(people.items(),hidden,np.split(ids,ends[:-1]),strict=True):
            with np.load(checked(prior.BANK/'inputs'/(person+'.npz'),pin)) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                check(not np.intersect1d(cells,f['reference_ids']).size,'Duplicate cell')
                values.append(measure(f['x'],f['y'],p))
        files[name] = save(out/name,people=list(people),profile=values)
        print(site,len(values),flush=True)
    return write(out/'issued.json',dict(study=997,source=CACHE,lock=lock,files=files))


def locations(data,training):
    check(len(set(training))==len(training)==4,'Four training cohorts')
    center = np.mean([data[s].mean(0) for s in training],0)
    var = np.mean([((data[s]-center)**2).mean(0) for s in training],0)
    return np.stack((center,np.sqrt(var).clip(.04)))


def features(bank,z):
    a = bank[source.ANCHOR].mean(0)
    d = np.stack([.25*(a-.5),*[bank[g].mean(0)-a for g in FAMILIES],bank[285]-a])
    fixed = np.column_stack((2.7*(np.eye(6)-1/6),z))
    state = 6*(bank[285]-.5)
    def states(p):
        all_six = np.broadcast_to(p[:,None,:],(len(p),6,6))
        return np.concatenate((all_six,p[:,:,None],all_six*z[:,9:15],all_six*z[:,17:23]),axis=2)
    u = np.concatenate((np.broadcast_to(fixed,(len(a),*fixed.shape)),
                        states(state),states(np.roll(state,1,axis=0))),axis=2)
    x = (u.transpose(2,0,1)[:,None]*d).reshape(-1,len(a),6)/np.sqrt(48)
    x -= x.mean(1,keepdims=True)
    return x


def selections():
    contexts = np.arange(48)
    columns = np.arange(67*8).reshape(67,8)
    for mode in MODES:
        ids = {'marker':contexts[:6],'no_marker':contexts[6:],'no_profile':np.r_[0:6,29:36],
               'no_errors':np.r_[0:21,29:42],'no_state':contexts[:29],
               'displaced':np.r_[0:29,48:67],'additive':contexts[:36]}.get(mode,contexts)
        yield mode,columns[ids].ravel(),{'weak':.0004,'strong':.04}.get(mode,.004)


def fit(grams):
    check(grams.shape==(4,537,537) and (grams[:,0,0]>0).all(),'Site residual moments')
    q = (grams/grams[:,0,0,None,None]).mean(0)
    weights = np.zeros((10,536))
    for j,(_,ids,penalty) in enumerate(selections()):
        columns = ids+1
        g = q[np.ix_(columns,columns)]
        weights[j,ids] = np.linalg.solve(g+penalty*np.eye(len(ids)),-q[columns,0])
    return weights


def issue(root,index,lock,profiles):
    note = read(checked(root/'profiles'/'issued.json',profiles))
    check(note['lock']==lock and note['source']==CACHE,'Profile manifest')
    sites = source.site_map()
    data = {}
    for site,people in sites.items():
        name = site+'.npz'
        with np.load(checked(root/'profiles'/name,note['files'][name])) as f:
            check(f['people'].tolist()==list(people),'Site alignment')
            data[site] = f['profile']
    before = read(checked(ROOT/'issued.json',ISSUE))
    source_note = read(checked(ROOT/'profiles/issued.json',before['profiles']))
    inherited = ROOT/str(index)
    old = read(checked(inherited/'issued.json',before['pairs'][index]))
    archive,replay = source.old.recovered(index,old['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index])==old['pair'] and training==old['allowed'] and
          set(training)==set(sites)-set(pair) and old['source']==source.PINS[index],'Exclusion')
    for s in training:
        check(set(replay['inner'][s]['training'])==set(training)-{s},'Inner split')
    with np.load(checked(inherited/'fit.npz',old['files']['fit.npz'])) as f:
        start = f['weights'][0]
        expected = (f['grams']@start)@start
    mean,sd = locations(data,training)
    def rows(site):
        values = ((data[site]-mean)/sd).clip(-3,3)
        records = parent.records(ROOT,site,sites[site],source_note,archive,replay)
        for (person,ids,bank),z in zip(records,values,strict=True):
            pred = (start@bank.reshape(310,-1)).reshape(len(ids),6)
            yield person,ids,pred,features(bank,z)
    reader = base.reader()
    grams = []
    for j,site in enumerate(training):
        total = np.zeros((537,537))
        for person,_,pred,x in rows(site):
            err = pred-base.targets(reader,training,site,person)
            u = np.vstack((err.ravel(),x.reshape(536,-1)))
            total += u@u.T/err.size
        grams.append(total/len(sites[site]))
        check(abs(grams[j][0,0]-expected[j])<2.e-14,'Starting residuals')
        print('Training',site,flush=True)
    grams = np.array(grams)
    weights = fit(grams)
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',weights=weights,grams=grams,mean=mean,sd=sd)}
    for site in pair:
        for person,ids,pred,x in rows(site):
            file = person+'.npz'
            with np.load(checked(inherited/file,old['files'][file])) as f:
                np.testing.assert_array_equal(ids,f['ids'])
                np.testing.assert_allclose(source.project(pred),f['pred'][0],atol=2e-13,rtol=0.)
            values = pred+(weights@x.reshape(536,-1)).reshape(len(weights),len(ids),6)
            forecasts = np.stack([source.project(v) for v in values])
            np.testing.assert_allclose(forecasts.mean(1),.5,atol=2e-12,rtol=0.)
            files[file] = save(dest/file,ids=ids,pred=forecasts)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=997,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=old['replay'],profiles=profiles,parent=before['pairs'][index],
                 files=files))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    lock = program(dest)
    print(build(dest,lock) if sys.argv[2]=='profiles' else issue(dest,int(sys.argv[2]),lock,sys.argv[3]))
