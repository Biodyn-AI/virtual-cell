"""1031. Independent subset decomposition, fit and complete historical replay."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from itertools import combinations
from math import comb
from scipy.linalg import block_diag,solve as linear_solve
from scripts import five_expected_rank_run as prior


if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-recalibration'
PREVIOUS = '585bf61dabcba5ad28cc29e5e8c6de083a9c2f19bb87506b1b51a8ac2bb281e5'
LOCK = '9abcada40182a865e1a040e22c17f17cf68a3f47affbf3c0c278da6e73fedf6a'
PROGRAM = '3907e9df7488c2a01057d4ad7d3028417bd5f8afe06d9cdd65358c4099ed419a'
GROUP_PIN = '75b0df18df276eb3ce63165d8b5f83f216ebbfea92c21e719310fe9cb789d787'
PLAN = '9b72fa403ce00bb398fbd030353e1168e0e1097d34c71d0392501a022d1b7c64'
recal = prior.load_module(prior.REPO/'scripts/systems_protein_recalibration_verify.py',
                          '0e1d3971899321ad44b159f8e27a61c2f64ccc81ab47250feb4383426ae93cb6')
marginal = recal.marginal
spectral = marginal.spectral
distilled = spectral.distilled
original_review = distilled.original_review
previous_review = original_review.previous_review
last_review,earlier = previous_review.last_review,previous_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
NAMES = ['coalitions1031']+['coalitions1031/'+k for k in [
    'no_pairs','pooled','no_experts','no_anchor','coarse','fine','displaced','shared','no_residual']]
REQUIRED = ['full','previous','orderflow991','recalibration1025',*NAMES[1:]]
RESOLUTION = [0,0,0,0,0,1,2,3,0,0]


def bins(x):
    columns = []
    for z in x.T:
        ordered = np.sort(z)
        rank = ordered.searchsorted(z)+ordered.searchsorted(z,side='right')
        columns.append(rank/(2*len(z)))
    return np.floor(np.array([3,6])[:,None,None]*np.column_stack(columns)).astype(int)


def check_profiles(root,sites,note):
    assert note['study']==1031 and note['resolutions']==[3,6]
    assert note['lock']==PROGRAM and note['plan']==PLAN and note['source']==prior.MANIFEST
    profiles,report = {},{}
    for site,people in sites.items():
        file = site+'.npz'
        with np.load(check(root/'profiles'/file,note['files'][file])) as f:
            ids,ends,groups = f['ids'],f['ends'],f['groups']
        panels = []
        start = 0
        for (person,pin),stop in zip(people.items(),ends,strict=True):
            with np.load(check(prior.BANK/'inputs'/(person+'.npz'),pin)) as archive:
                cells = archive['ids']
                refs = archive['reference_ids']
                assert len(refs)==128 and len(np.unique(np.r_[cells,refs]))==len(cells)+128
                np.testing.assert_array_equal(cells,ids[start:stop])
                rows = bins(archive['query'])
                np.testing.assert_array_equal(groups[:,start:stop],rows)
            panels.append((cells,rows))
            start = stop
        assert start==len(ids)
        profiles[site] = panels
        report[site] = dict(groups=groups.size,people=len(panels),cells=len(ids))
        print('Grouping',site,report[site],flush=True)
    return profiles,report


def effects(groups,values):
    """Sort rows by each subset, then invert the subset sums into pure terms."""
    increments = {():np.broadcast_to(values.mean(0),values.shape)}
    for size in range(1,6):
        for subset in combinations(range(5),size):
            values_to_match = groups[:,subset]
            order = np.lexsort(values_to_match.T)
            starts = np.r_[0,np.flatnonzero(np.any(np.diff(values_to_match[order],axis=0),axis=1))+1]
            sizes = np.diff(np.r_[starts,len(order)])
            averages = np.add.reduceat(values[order],starts,axis=0)/sizes[:,None]
            value = np.empty_like(values)
            value[order] = np.repeat(averages,sizes,axis=0)
            increments[subset] = value
    residual = values-increments[tuple(range(5))]
    for j in range(5):
        for subset in increments:
            if j in subset:
                increments[subset] -= increments[tuple(k for k in subset if k!=j)]
    # Every interaction of order d >= 2 shares its effect equally across all
    # pairs it contains. This is equivalent to the weighted second differences.
    terms = [increments[(j,)] for j in range(5)]
    for i,j in combinations(range(5),2):
        terms.append(sum(t/comb(len(s),2) for s,t in increments.items() if i in s and j in s))
    array = np.stack(terms+[residual])
    np.testing.assert_allclose(array.sum(0),values-values.mean(0),atol=2.e-12,rtol=0.)
    return array


def mapping(index):
    labels = []
    for i in range(80):
        view,pos = divmod(i,16)
        if (index==3 and view) or (index==4 and not view) or (index==9 and pos==15):
            labels.append(-1)
        elif index==2:
            labels.append(view)
        elif index==1 and 5<=pos<15:
            labels.append(16*view+5)
        else:
            labels.append(i)
    return (np.array(labels)[:,None]==np.unique([k for k in labels if k>=0])).astype(float)


def solve(grams):
    denominator = grams[:,0,:,0,0].mean(-1)
    per_marker = sum(site/value for site,value in zip(grams,denominator,strict=True))/24
    weights = []
    for i,r in enumerate(RESOLUTION):
        design = mapping(i)
        q = design.T@per_marker[r,:,1:,1:]@design
        rhs = -per_marker[r,:,0,1:]@design
        if i==8:
            w = linear_solve(q.sum(0)+.01*np.eye(len(q[0])),rhs.sum(0),assume_a='pos')
            combined = np.tile(w,(6,1))
        else:
            # Eliminate the common coefficient analytically. With six markers
            # and penalty 9 on deviations its optimum is 9/55 times their sum.
            penalty = .09*np.kron(np.eye(6)-9/55,np.eye(design.shape[1]))
            system = block_diag(*q)+penalty
            w = linear_solve(system,rhs.ravel(),assume_a='pos')
            combined = w.reshape(6,-1)
        weights.append(combined@design.T)
    return np.stack(weights)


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
    assert receipt['names']==NAMES and receipt['study']==1031
    old_folder,saved = layers[-7]
    assert receipt['parent']==prior.digest(old_folder/'issued.json') and saved['allowed']==allowed
    assert saved['pair']==pair and saved['profiles']==prior.digest(original_review.PARENT/'profiles/issued.json')
    with np.load(check(old_folder/'fit.npz',saved['files']['fit.npz'])) as f:
        anchor = f['weights'][0]
        expected = np.einsum('i,nij,j->n',anchor,f['grams'],anchor)
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,alternate = f['weights'],f['grams'],f['independent']
    np.testing.assert_allclose(gram[:,:,:,0,0].mean(2),np.tile(expected[:,None],(1,4)),rtol=0.,atol=2.e-13)
    discrepancy = float(abs(gram-alternate).max())
    assert discrepancy<2e-13
    proof = float(np.max(abs(weights-solve(alternate))))
    assert proof<1.e-10
    return (note,path,prior_bank,weights,anchor),dict(gram_gap=discrepancy,solution_gap=proof)


def correct(weights,a,bank,groups):
    views = [a,sum(bank[i] for i in [146,150,154,181])/4-a,bank[96]-a,bank[53]-a,bank[285]-a]
    pred = np.concatenate(views,axis=1)
    coarse,fine = (effects(g,pred) for g in groups)
    displaced = sum(effects(np.r_[g[-1:],g[:-1]],pred) for g in groups)/2
    forms = [(coarse+fine)/2,coarse,fine,displaced]
    estimates = []
    for mode,w in zip(RESOLUTION,weights,strict=True):
        terms = forms[mode].reshape(16,len(a),5,6)
        delta = np.einsum('jnkm,mkj->nm',terms,w.reshape(6,5,16))
        estimates.append(old.project(a+delta))
    return np.stack(estimates)


def reconstructed(info,site,roster,examples):
    note,path,archive,weights,anchor = info
    raw = previous_review.records(original_review.PARENT,site,roster,note,path,archive)
    for (name,ids,bank),(matched,groups) in zip(raw,examples,strict=True):
        np.testing.assert_array_equal(ids,matched)
        a = np.einsum('i,ijk->jk',anchor,bank)
        yield name,ids,correct(weights,a,bank,groups)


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
        v.audit.rank_guard(bank[373:])
        gap = max(gap,float(abs(estimate-bank[373:]).max()))
        truth = old.ranks(answer(site,key))
        costs.append(v.audit.recover(bank,truth))
        for label,name in contributions.items():
            terms[label] += (risk(name)-risk(NAMES[0])).mean(0)/len(roster)
    assert gap<3e-12,gap
    return np.stack(costs),gap,terms


def verify(root,pin):
    for name,pinned in [('program',PROGRAM),('calibration',LOCK)]:
        manifest = check(root/(name+'.sha256'),pinned)
        for line in manifest.read_text().splitlines():
            sha,path = line.split('  ')
            check(root/'repo'/path,sha)
            check(prior.REPO/path,sha)
    doc = g.read_scores(root,pin)
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==1031
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    assert [doc['methods'][i] for i in (146,150,154,181,96,53)]==[
        'sweep_direct','schedule_direct','cumulative_direct','regret_local','cohort_dpt_adjusted','range_shared']
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    marginal_results = g.read_scores(recal.PARENT,previous['previous'])
    first1020 = prior.read(check(recal.PARENT/'issued.json',marginal_results['issue']))
    spectrum = g.read_scores(marginal.PARENT,marginal_results['previous'])
    first1013 = prior.read(check(marginal.PARENT/'issued.json',spectrum['issue']))
    distillation = g.read_scores(spectral.PARENT,spectrum['previous'])
    first1005 = prior.read(check(spectral.PARENT/'issued.json',distillation['issue']))
    specialist = g.read_scores(distilled.PARENT,distillation['previous'])
    first997 = prior.read(check(distilled.PARENT/'issued.json',specialist['issue']))
    orderflow = g.read_scores(original_review.PARENT,specialist['previous'])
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
    settings = g.definitions(doc['methods'],373,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES+previous_review.NAMES+original_review.NAMES+distilled.NAMES+spectral.NAMES+marginal.NAMES+recal.NAMES:
        settings[2][key] = (373,key)
    assert issue['profiles']==GROUP_PIN
    data,profiles = check_profiles(root,sites,note)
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
        spec_path = distilled.PARENT/str(i)
        spec_receipt = prior.read(check(spec_path/'issued.json',first997['pairs'][i]))
        dist_path = spectral.PARENT/str(i)
        dist_receipt = prior.read(check(dist_path/'issued.json',first1005['pairs'][i]))
        spectrum_path = marginal.PARENT/str(i)
        spectrum_receipt = prior.read(check(spectrum_path/'issued.json',first1013['pairs'][i]))
        marginal_path = recal.PARENT/str(i)
        marginal_receipt = prior.read(check(marginal_path/'issued.json',first1020['pairs'][i]))
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),(cost_path,cost_receipt),
                                                          (order_path,order_receipt),(spec_path,spec_receipt),
                                                          (dist_path,dist_receipt),(spectrum_path,spectrum_receipt),
                                                          (marginal_path,marginal_receipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        info,report = audit_fit(i,layers,terms991,issue,sites)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','recalibration1025','orderflow991','coalitions1031/pooled')}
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
    g.verify_decision(doc,REQUIRED)
    assert sum(a['entries'] for a in reports.values())==140*219842
    output = dict(study=1031,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
