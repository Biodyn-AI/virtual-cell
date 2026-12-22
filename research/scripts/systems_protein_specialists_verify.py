"""997. Recompute the rank transfer by marker and validate every paired assessment."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata
from scripts import five_expected_rank_run as prior


if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-orderflow'
PREVIOUS = 'e4daf2c2b111fc6312b1e333d2a079b4c4286fb6da511a6bf35b4e6345901263'
LOCK = 'ed8e3764b8540229707f1537bf058a5658ad59c829b7306ee13fe7be6ac4a756'
previous_review = prior.load_module(prior.REPO/'scripts/systems_protein_orderflow_verify.py',
                                   'c8dd3323a627ef299c9fc7229b841fa328538053e00762f3719947afac4bd121')
last_review,earlier = previous_review.last_review,previous_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
MODES = ['joint','marker','no_marker','no_profile','no_errors','no_state','displaced','additive','weak','strong']
NAMES = ['specialists997']+['specialists997/'+k for k in MODES[1:]]


def associations(x,y,predicted):
    def ranks(a):
        return (rankdata(a,axis=0)-.5)/len(a)-.5
    paired = ranks(y)
    z = np.hstack((ranks(x),paired))
    p = predicted-.5
    e = np.concatenate([32*ranks(rows)/31 for rows in np.split(y,4)])-p
    rows = []
    for k,target in enumerate(y.T):
        u = np.log(1.+target.astype(float))
        row = [u.mean(),u.std(),np.mean(target==0),np.mean(target[:,None]==target)]
        row.extend(12*(z*paired[:,k,None]).mean(0))
        row.extend([12*np.mean(p[:,k]**2),12*np.mean(e[:,k]**2)])
        row.extend(12*np.mean(e[:,k,None]*p,0))
        rows.append(row)
    return np.array(rows)


def recover(x,z):
    # Build one marker at a time, retaining the registered interleaving.
    p = x[285]*6-3
    anchor = (x[146]+x[150]+x[154]+x[181])*.25
    family = [[93,96],[192,188,194],[204,203,198],[214,213,207],[183,176,177],[143,60,132],[285]]
    directions = np.stack([.25*(anchor-.5),*[x[k].mean(0)-anchor for k in family]],axis=2)
    result = np.empty((536,len(p),6))
    for k in range(6):
        label = np.full(6,-.45)
        label[k] += 2.7
        fixed = np.tile(np.r_[label,z[k]],(len(p),1))
        state = np.column_stack((p,p[:,k],p*z[k,9:15],p*z[k,17:23]))
        h = np.column_stack((fixed,state,state[np.arange(len(p))-1]))
        term = np.einsum('ij,ik->jki',h,directions[:,k]).reshape(536,len(p))
        result[:,:,k] = (term-term.mean(1,keepdims=True))/np.sqrt(48)
    return result


def columns():
    specs = [range(48),range(6),range(6,48),[*range(6),*range(29,36)],
             [*range(21),*range(29,42)],range(29),[*range(29),*range(48,67)],
             range(36),range(48),range(48)]
    for allowed in specs:
        yield np.array([j for j in range(536) if j//8 in allowed])


def reestimate(products):
    q = sum(m/m[0,0] for m in products)/4
    weights = np.zeros((10,536))
    for j,k in enumerate(columns()):
        ridge = [.004]*8+[.0004,.04]
        h = q[1:,1:][k][:,k]+np.eye(len(k))*ridge[j]
        weights[j,k] = solve(h,-q[0,1:][k],assume_a='pos')
    return weights


def check_profiles(root,sites,note,first973):
    directory = last_review.PARENT/'masked'
    masked = prior.read(check(directory/'issued.json',first973['masked']))
    assert note['source']==first973['masked'] and note['study']==997 and note['lock']==LOCK
    reports,data = {},{}
    people = prior.read(check(prior.BANK/'manifest.json',prior.MANIFEST))['sites']
    for site,roster in sites.items():
        name = site+'.npz'
        with np.load(check(root/'profiles'/name,note['files'][name])) as f:
            assert f['people'].tolist()==list(roster)
            expected = f['profile']
        with np.load(check(directory/name,masked['files'][name])) as f:
            p,ids,ends = f['masked'][0],f['ids'],f['ends']
        values = []
        for key,pred,cells in zip(roster,p,np.split(ids,ends[:-1]),strict=True):
            with np.load(check(prior.BANK/'inputs'/(key+'.npz'),people[site][key])) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                assert not np.intersect1d(cells,f['reference_ids']).size
                values.append(associations(f['x'],f['y'],pred))
        data[site] = np.stack(values)
        np.testing.assert_allclose(data[site],expected,atol=2.e-13,rtol=0.)
        reports[site] = dict(gap=float(np.abs(data[site]-expected).max()),entries=expected.size)
        print(site,reports[site],flush=True)
    return data,reports


def records(info,site,roster):
    note,path,archive,start,z = info
    raw = previous_review.records(PARENT,site,roster,note,path,archive)
    for (name,ids,x),stats in zip(raw,z[site],strict=True):
        yield name,ids,np.einsum('i,ijk->jk',start,x),recover(x,stats)


def audit_fit(root,i,layers,note,issued,sites,answer,data):
    head = layers[3][1]
    folder,receipt = layers[-1]
    path = s.EARLIER/('replay'+str(i))
    prior_bank = prior.read(check(path/'issued.json',head['replay']))
    pair = prior.SITES[2*i:2*i+2]
    allowed = [x for x in sites if x not in pair]
    assert receipt['pair']==prior_bank['pair']==pair and receipt['allowed']==prior_bank['allowed']==allowed
    assert receipt['lock']==LOCK and receipt['source']==prior.digest(layers[3][0]/'issued.json')
    assert receipt['profiles']==issued['profiles'] and receipt['replay']==head['replay']
    assert receipt['names']==NAMES and receipt['study']==997
    old_folder,saved = layers[-2]
    assert receipt['parent']==prior.digest(old_folder/'issued.json') and saved['allowed']==allowed
    assert saved['pair']==pair and saved['profiles']==prior.digest(PARENT/'profiles/issued.json')
    with np.load(check(old_folder/'fit.npz',saved['files']['fit.npz'])) as f:
        start = f['weights'][0]
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,mean,sd = f['weights'],f['grams'],f['mean'],f['sd']
    all_rows = np.concatenate([data[t] for t in allowed])
    mass = np.concatenate([np.full(len(data[t]),1/(4*len(data[t]))) for t in allowed])
    center = np.average(all_rows,axis=0,weights=mass)
    spread = np.maximum(.04,np.sqrt(np.average((all_rows-center)**2,axis=0,weights=mass)))
    np.testing.assert_allclose(center,mean,rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(spread,sd,rtol=0.,atol=1.e-13)
    z = {t:np.clip((a-center)/spread,-3,3) for t,a in data.items()}
    info = note,path,prior_bank,start,z
    rebuilt = []
    for site in allowed:
        assert set(prior_bank['inner'][site]['training'])==set(allowed)-{site}
        total = np.zeros((537,537))
        for person,_,pred,x in records(info,site,sites[site]):
            err = pred-old.ranks(answer(site,person))
            for j in range(6):
                h = np.vstack((err[:,j],x[:,:,j]))
                total += h@h.T/err.size
        rebuilt.append(total/len(sites[site]))
    peak = float(np.abs(gram-rebuilt).max())
    assert peak<2e-13,peak
    w = reestimate(rebuilt)
    fit_gap = float(abs(w-weights).max())
    assert fit_gap<2e-11,fit_gap
    return info,w,dict(gram_gap=peak,fit_gap=fit_gap)


def replay_site(root,site,roster,layers,info,w,contributions,answer,methods):
    def risk(name):
        parts = name.split(':')
        alpha = float(parts[0])/100 if len(parts)==2 else .5
        indices = parts[-1].split('+')
        return (alpha*bank[methods.index(indices[0])]+(1-alpha)*bank[methods.index(indices[-1])]-truth)**2
    costs = []
    gap = 0.
    terms = {k:np.zeros(6) for k in contributions}
    for key,ids,pred,x in records(info,site,roster):
        bank = g.gather(layers,key,ids)
        reconstructed = np.stack([old.project(pred+np.einsum('i,ijk->jk',a,x)) for a in w])
        v.audit.rank_guard(bank[323:])
        gap = max(gap,float(abs(reconstructed-bank[323:]).max()))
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
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==997
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    costain = g.read_scores(previous_review.PARENT,previous['previous'])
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
    settings = g.definitions(doc['methods'],323,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES+previous_review.NAMES:
        settings[2][key] = (323,key)
    data,profiles = check_profiles(root,sites,note,first973)
    terms991 = prior.read(check(PARENT/'profiles/issued.json',last['profiles']))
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
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),(cost_path,cost_receipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        info,w,report = audit_fit(root,i,layers,terms991,issue,sites,answer,data)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','orderflow991',NAMES[1])}
            panel,err,terms = replay_site(root,site,sites[site],layers,info,w,names,answer,doc['methods'])
            for k,values in terms.items():
                np.testing.assert_allclose(values,doc['markers'][site][k],atol=2e-13,rtol=0.)
            key = site+'.npy'
            saved = np.load(check(root/'scores'/key,doc['files'][key]))
            gap = float(abs(panel-saved).max())
            assert gap<2e-13
            g.verify_intervals(panel,prior.SITES.index(site),doc,settings,historical[site])
            reports[site] = dict(entries=panel.size,estimate_gap=err,loss_gap=gap,contrasts=len(settings[2]))
            print('Verified',site,reports[site],flush=True)
    g.verify_decision(doc,['full','previous','orderflow991',*[NAMES[j] for j in (1,4,5,6,7)]])
    assert sum(a['entries'] for a in reports.values())==140*166167
    output = dict(study=997,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
