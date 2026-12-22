"""Independently verify 1005 teacher variation, pooled equations and loss comparisons."""
from itertools import combinations
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import block_diag, eigh, solve
from scipy.stats import rankdata
from scripts import five_expected_rank_run as prior


if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-specialists'
PREVIOUS = '7b8840fd17e24439b8fe5db0d7da9b97d0c8673d2e6a981b8937dcb93e320b37'
LOCK = 'e0379af80010f08c405a9f465ef9cc89a8cde581b99f1901c1871fa90481cadf'
original_review = prior.load_module(prior.REPO/'scripts/systems_protein_specialists_verify.py',
                                    '0a62f54f666967d258bbd3c9f917dd3aaebee1a2d968d9825cfbb180c36a42d7')
previous_review = original_review.previous_review
last_review,earlier = previous_review.last_review,previous_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
MODES = ['joint','center','shared','personal','cycle','no_offset','equal','single','weak','strong']
NAMES = ['distillation1005']+['distillation1005/'+k for k in MODES[1:]]


def enumerate_best(grams,mode):
    """Enumerate pairs explicitly and compute their quadratic loss separately."""
    n = grams.shape[1]
    pool = [(i,i,1.) for i in range(n)]
    if mode!='single':
        pool.extend((a,b,f) for a,b in combinations(range(n),2) for f in (.25,.5,.75))
    i,j = np.array([x[:2] for x in pool]).T
    u = np.array([x[2] for x in pool])
    projected = [u*u*q[i,i]+(1-u)*(1-u)*q[j,j]+2*u*(1-u)*q[i,j] for q in grams]
    risk = np.stack([r/r.min() for r in projected])
    # Cutting eleven positions at three distinct points gives all 165 site mixtures.
    cuts = [(2,5,8)] if mode=='equal' else combinations(range(11),3)
    selected = []
    for a,b,c in cuts:
        score = np.array([a,b-a-1,c-b-1,10-c])@risk
        cutoff = np.partition(score,15)[15]
        kept = np.nonzero(score<=cutoff)[0]
        selected.extend(kept[score[kept].argsort(kind='stable')[:16]])
    row = np.arange(len(selected))
    teachers = np.zeros((len(row),n))
    teachers[row,i[selected]] += u[selected]
    teachers[row,j[selected]] += 1-u[selected]
    return teachers


def visible(x,q,y,p):
    z = np.vstack((x,q))
    a = (2*rankdata(z,axis=0)-1-len(z))/len(z)
    cols = list(a.T)+list((z>0).T)+[a[:,j]*a[:,k] for j in range(5) for k in range(j,5)]
    u = np.column_stack([c/max(.2,np.std(c)) for c in cols])
    parts = np.split(u,[32,64,96,128])
    r = np.vstack([v-v.mean(0) for v in parts[:4]])
    e = np.vstack([(rankdata(b,axis=0)-1)/31 for b in np.split(y,4)])-p
    return r,parts[-1]-parts[-1].mean(0),e


def check_profiles(root,sites,note,first973):
    directory = last_review.PARENT/'masked'
    masked = prior.read(check(directory/'issued.json',first973['masked']))
    assert note['source']==first973['masked'] and note['study']==1005 and note['lock']==LOCK
    reports,summaries = {},{}
    people = prior.read(check(prior.BANK/'manifest.json',prior.MANIFEST))['sites']
    for site,roster in sites.items():
        name = site+'.npz'
        with np.load(check(directory/name,masked['files'][name])) as f:
            p,ids,ends = f['masked'][0],f['ids'],f['ends']
        values = []
        for key,pred,cells in zip(roster,p,np.split(ids,ends[:-1]),strict=True):
            with np.load(check(prior.BANK/'inputs'/(key+'.npz'),people[site][key])) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                assert not np.intersect1d(cells,f['reference_ids']).size
                values.append(visible(f['x'],f['query'],f['y'],pred))
        r,q,e = zip(*values,strict=True)
        profiles = dict(r=np.stack(r),q=np.vstack(q),e=np.stack(e))
        with np.load(check(root/'profiles'/name,note['files'][name])) as f:
            assert f['people'].tolist()==list(roster)
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            gap = max(float(abs(a-f[k]).max()) for k,a in profiles.items())
        assert gap<3.e-13
        summaries[site] = values
        reports[site] = dict(gap=gap,entries=sum(a.size for a in profiles.values()))
        print(site,reports[site],flush=True)
    return summaries,reports


def audit_fit(i,layers,note,issued,sites):
    head = layers[3][1]
    folder,receipt = layers[-1]
    path = s.EARLIER/('replay'+str(i))
    prior_bank = prior.read(check(path/'issued.json',head['replay']))
    pair = prior.SITES[2*i:2*i+2]
    allowed = [x for x in sites if x not in pair]
    assert receipt['pair']==prior_bank['pair']==pair and receipt['allowed']==prior_bank['allowed']==allowed
    for site in allowed:
        assert set(prior_bank['inner'][site]['training'])==set(allowed)-{site}
    assert receipt['lock']==LOCK and receipt['source']==prior.digest(layers[3][0]/'issued.json')
    assert receipt['profiles']==issued['profiles'] and receipt['replay']==head['replay']
    assert receipt['names']==NAMES and receipt['study']==1005
    old_folder,saved = layers[-3]
    assert receipt['parent']==prior.digest(old_folder/'issued.json') and saved['allowed']==allowed
    assert saved['pair']==pair and saved['profiles']==prior.digest(original_review.PARENT/'profiles/issued.json')
    with np.load(check(old_folder/'fit.npz',saved['files']['fit.npz'])) as f:
        start,grams = f['weights'][0],f['grams']
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        np.testing.assert_array_equal(f['center'],start)
        directions = f['directions']
    report = {}
    indices = [*range(215),285]
    for draws,mode in zip(directions,['joint','equal','single'],strict=True):
        teachers = enumerate_best(grams[:,indices,:][:,:,indices],mode)
        diff = np.broadcast_to(-start,(len(teachers),len(start))).copy()
        diff[:,indices] += teachers
        cov = diff.T@diff/len(diff)
        eig,evec = eigh(cov)
        covariance = (evec[:,-16:]*eig[-16:])@evec[:,-16:].T
        gap = float(abs(draws.T@draws-covariance).max())
        assert gap<1e-11,gap
        report[mode] = dict(covariance_gap=gap,distinct=len(np.unique(teachers,axis=0)),
                            captured=float(eig[-16:].sum()/eig.sum()))
    return (note,path,prior_bank,start,directions),report


def constraints(bank,center,directions,r,q,e):
    # Work in the original moment coordinates with inverse covariance weights.
    p = np.einsum('a,anm->nm',center,bank)
    delta = np.stack([np.einsum('da,anm->nmd',basis,bank) for basis in directions])
    delta -= delta.mean(1,keepdims=True)
    residual = np.vstack([b[np.arange(32)-1] for b in np.split(e,4)])
    answer = r.T@e/128
    adjust = (q.T@p-q.T@bank[285])/len(q)
    rhs = [answer-adjust,r.T@residual/128-adjust,answer]
    moments = np.einsum('np,anmd->ampd',q,delta)/len(q)
    precision = 1600*solve(.2*np.eye(25)+r.T@r/128,np.eye(25),assume_a='pos')
    return p,delta,rhs,moments,precision


def forecasts(rows):
    # Solve the full joint normal equations without the production Schur reduction.
    n = len(rows)
    for mode in MODES:
        estimates = [r[0].copy() for r in rows]
        if mode!='center':
            j = {'equal':1,'single':2}.get(mode,0)
            k = {'cycle':1,'no_offset':2}.get(mode,0)
            for marker in range(6):
                blocks,terms = [],[]
                for _,_,d,h,precision in rows:
                    z = h[j,marker]
                    blocks.append(z.T@precision@z)
                    terms.append(z.T@precision@d[k][:,marker])
                scale = {'weak':.1,'strong':10.}.get(mode,1.)
                if mode=='shared':
                    w = [solve(sum(blocks)+np.eye(16),sum(terms),assume_a='pos')]*n
                elif mode=='personal':
                    w = [solve(b+np.eye(16),t,assume_a='pos') for b,t in zip(blocks,terms,strict=True)]
                else:
                    matrix = block_diag(sum(blocks),*blocks)+4*scale*np.eye(16*(n+1))
                    matrix[:16,:16] -= 3*scale*np.eye(16)
                    matrix[:16,16:] = np.hstack(blocks)
                    matrix[16:,:16] = np.vstack(blocks)
                    solution = solve(matrix,np.concatenate([sum(terms),*terms]),assume_a='pos')
                    w = solution[:16]+solution[16:].reshape(n,16)
                for person,row in enumerate(rows):
                    estimates[person][:,marker] += row[1][j,:,marker]@w[person]
        yield [old.project(p) for p in estimates]


def reconstructed(info,site,roster,examples):
    note,path,archive,start,directions = info
    raw = previous_review.records(original_review.PARENT,site,roster,note,path,archive)
    keys,rows = [],[]
    for (name,ids,bank),paired in zip(raw,examples,strict=True):
        keys.append((name,ids))
        rows.append(constraints(bank,start,directions,*paired))
    for (name,ids),pred in zip(keys,zip(*forecasts(rows),strict=True),strict=True):
        yield name,ids,np.stack(pred)


def replay_site(root,site,roster,layers,info,examples,contributions,answer,methods):
    def risk(name):
        parts = name.split(':')
        alpha = float(parts[0])/100 if len(parts)==2 else .5
        indices = parts[-1].split('+')
        return (alpha*bank[methods.index(indices[0])]+(1-alpha)*bank[methods.index(indices[-1])]-truth)**2
    costs = []
    gap = 0.
    terms = {k:np.zeros(6) for k in contributions}
    for key,ids,estimate in reconstructed(info,site,roster,examples):
        bank = g.gather(layers,key,ids)
        v.audit.rank_guard(bank[333:])
        gap = max(gap,float(abs(estimate-bank[333:]).max()))
        truth = old.ranks(answer(site,key))
        costs.append(v.audit.recover(bank,truth))
        for label,name in contributions.items():
            terms[label] += (risk(name)-risk(NAMES[0])).mean(0)/len(roster)
    assert gap<3e-12,gap
    return np.stack(costs),gap,terms


def verify(root,pin):
    check(root/'program.sha256',LOCK)
    for line in (root/'program.sha256').read_text().splitlines():
        sha,path = line.split('  ')
        check(root/'repo'/path,sha)
        check(prior.REPO/path,sha)
    doc = g.read_scores(root,pin)
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==1005
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    orderflow = g.read_scores(original_review.PARENT,previous['previous'])
    first991 = prior.read(check(original_review.PARENT/'issued.json',orderflow['issue']))
    costain = g.read_scores(previous_review.PARENT,orderflow['previous'])
    first983 = prior.read(check(previous_review.PARENT/'issued.json',costain['issue']))
    crossfit = g.read_scores(last_review.PARENT,costain['previous'])
    first973 = prior.read(check(last_review.PARENT/'issued.json',crossfit['issue']))
    transplant = g.read_scores(earlier.PARENT,crossfit['previous'])
    penultimate = prior.read(check(earlier.PARENT/'issued.json',transplant['issue']))
    first,_,sites,answer = s.source()
    assert issue['sites']==list(sites)
    before = g.read_scores(g.PREV,g.PIN)
    states = json.loads(gzip.decompress(check(v.STATES/'scores/comparisons.json.gz',v.EARLIER).read_bytes()))
    historical = json.loads(gzip.decompress(check(v.PREV/'analysis/bounds.json.gz',first['earlier']).read_bytes()))['sites']
    gradients = g.read_scores(g.ROOT,transplant['previous'])
    settings = g.definitions(doc['methods'],333,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES+previous_review.NAMES+original_review.NAMES:
        settings[2][key] = (333,key)
    data,profiles = check_profiles(root,sites,note,first973)
    terms991 = prior.read(check(original_review.PARENT/'profiles/issued.json',first991['profiles']))
    fits = []
    reports = {}
    for i,pair_pin in enumerate(issue['pairs']):
        folder = root/str(i)
        fit = prior.read(check(folder/'issued.json',pair_pin))
        parent_folder = PARENT/str(i)
        parent_receipt = prior.read(check(parent_folder/'issued.json',last['pairs'][i]))
        crosspath = last_review.PARENT/str(i)
        crossreceipt = prior.read(check(crosspath/'issued.json',first973['pairs'][i]))
        cost_path = previous_review.PARENT/str(i)
        cost_receipt = prior.read(check(cost_path/'issued.json',first983['pairs'][i]))
        order_path = original_review.PARENT/str(i)
        order_receipt = prior.read(check(order_path/'issued.json',first991['pairs'][i]))
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),(cost_path,cost_receipt),
                                                          (order_path,order_receipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        info,report = audit_fit(i,layers,terms991,issue,sites)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','specialists997',NAMES[1])}
            panel,err,terms = replay_site(root,site,sites[site],layers,info,data[site],names,answer,doc['methods'])
            for k,values in terms.items():
                np.testing.assert_allclose(values,doc['markers'][site][k],atol=2e-13,rtol=0.)
            key = site+'.npy'
            saved = np.load(check(root/'scores'/key,doc['files'][key]))
            gap = float(abs(panel-saved).max())
            assert gap<2e-13
            g.verify_intervals(panel,prior.SITES.index(site),doc,settings,historical[site])
            reports[site] = dict(entries=panel.size,estimate_gap=err,loss_gap=gap,contrasts=len(settings[2]))
            print('Verified',site,reports[site],flush=True)
    g.verify_decision(doc,['full','previous','specialists997',*[NAMES[j] for j in (1,2,3,4,6,7)]])
    assert sum(a['entries'] for a in reports.values())==140*176302
    output = dict(study=1005,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
