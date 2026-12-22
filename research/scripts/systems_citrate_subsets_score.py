"""Study 888. Exhaustive measurement contributions and paired donor checks."""
from itertools import permutations
from math import comb,factorial
from pathlib import Path
import json
import sys
import numpy as np
import torch

from scripts import systems_citrate_auxiliary_test as previous
from scripts import systems_citrate_subsets as forms
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PARENT = '18ba48efa9ac410ae2bc14895162a5750def4530f480e75f488810f8dc108669'
old = previous.old


def contributions(risk,n):
    """Average reductions over every ordering and verify via the subset formula."""
    require(risk.shape[1]==2**n,'Incomplete subset bank')
    out = np.zeros((len(risk),n))
    for order in permutations(range(n)):
        before = 0
        for j in order:
            after = before|(1<<j)
            out[:,j] += risk[:,before]-risk[:,after]
            before = after
    out /= factorial(n)
    audit = np.zeros_like(out)
    for j in range(n):
        for i in range(2**n):
            if not (i>>j)&1:
                audit[:,j] += (risk[:,i]-risk[:,i|(1<<j)])/(n*comb(n-1,i.bit_count()))
    np.testing.assert_allclose(audit,out,rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(out.sum(1),risk[:,0]-risk[:,-1],rtol=0.,atol=1.e-13)
    return out


def measure(additions,people,features,weights):
    p = len(features)
    count = 2**p
    values = np.column_stack([additions[:,:count-1],people])
    donor = contributions(values,p)
    changes = weights@donor
    n = len(donor)
    output = {}
    for j,label in enumerate(features):
        q = changes[:,j]
        delta = values[:,0]-values[:,1<<j]
        output[label] = dict(gain=q[0],omissions=q[1:n+1].tolist(),
            bounds=old.intervals(q[n+1:n+65537],None),alone=delta.mean(),
            alone_bounds=old.intervals(weights[n+1:n+65537]@delta,None))
    return output


def assess(root,site,latest,prev,earlier):
    base = root.parent
    folder = base/'2026-12-19-systems-citrate-joint-test'
    d,y,m,rows,roster,residual,singles,public,prior,leader,total,w,freq = previous.existing(folder,site,earlier)
    meta = prev['panels'][site]
    archive = base/'2026-12-19-systems-citrate-auxiliary-test'/'scores'
    with np.load(previous.checked(archive/(site+'_new.npz'),meta['file'])) as f:
        extra,hist = f['err'][:,-9:],f['loss']
        require(f['names'].tolist()[-9:]==forms.model.NAMES,'Wrong study 886 order')
    import csv,gzip
    with gzip.open(previous.checked(archive/'points.csv.gz',prev['points_sha256']),'rt') as f:
        entries = [r for r in csv.DictReader(f) if r['site']==site]
    losses = hist.mean(0)
    np.testing.assert_allclose(losses,[float(r['loss']) for r in entries],rtol=0.,atol=1.e-12)
    if losses.min()<prior[0]:
        leader = entries[losses.argmin()]['method']
    minimum = np.minimum(prior,old.verified_minimum(hist,w))
    total += len(entries)
    require(total==meta['expanded']+1,'Missing historical predictions')
    with np.load(previous.checked(root/(site+'_pred.npz'),latest['file'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        new = f['names'].tolist()
        require(new==latest['individuals'] and str(f['roster'])==roster,'Invalid issue')
        pred = f['pred'].transpose(1,0,2)
    require(pred.min()>=0 and abs(pred.sum(2)-m[:,None]).max()<1.e-12,'Invalid mass')
    error = np.concatenate([residual,extra,pred-y[:,None]],axis=1)
    singles += forms.model.NAMES
    terms,added,groups = previous.extend(d,singles,new,error)
    require(len(set(terms))==len(terms) and len(terms)==len(new)+3*(comb(len(new),2)+len(new)*len(singles)),
            'Incomplete new mixtures')
    names = singles+new
    people = old.average(d,.5*np.abs(error).sum(2))
    n = len(people)
    complete = people[:,singles.index('aux886/ridge')]
    shares = measure(added[:,[terms.index(k) for k in new]],complete,latest['measurements'],w)
    # Independent check of each new point and each person's loss by displacement.
    a,b,p = [],[],[]
    for key in terms:
        if key in new:
            left,right,rate = key,key,1.
        else:
            left,right = key[6:-1].rsplit(' | ',1)
            rate = int(key[3:5])/100.
        a.append(names.index(left))
        b.append(names.index(right))
        p.append(rate)
    gap = 0.
    for i in range(0,len(a),192):
        ix = slice(i,i+192)
        mix = error[:,b[ix]]+(error[:,a[ix]]-error[:,b[ix]])*np.array(p[ix])[None,:,None]
        alt = old.average(d,.5*np.linalg.norm(mix,axis=2,ord=1))
        gap = max(gap,abs(alt-added[:,ix]).max())
    require(gap<1.e-12,'Incorrect donor loss')
    points = [dict(site=site,method=name,loss=value,eligible=i<len(groups['eligible']))
              for i,(name,value) in enumerate(zip(terms,added.mean(0),strict=True))]
    records,omissions = [],[]
    trial = w@added[:,-1]
    def collect(key,against,winner,count):
        scores,drops = old.contrast(site,'TV',key,trial,against,n,freq,winner,count)
        records.extend(scores)
        omissions.extend(drops)
    collect('previous',minimum,leader,total)
    new_min = old.verified_minimum(added[:,groups['eligible']],w)
    own_min = old.verified_minimum(added[:,groups['own']],w)
    primary = np.minimum(minimum,new_min)
    for label,best,end in [('field',primary,len(groups['eligible'])),
                           ('expanded',np.minimum(primary,own_min),len(terms)-1)]:
        losses = added[:,:end].mean(0)
        winner = terms[losses.argmin()] if losses.min()<minimum[0] else leader
        require(abs(best[0]-min(losses.min(),minimum[0]))<1.e-12,'Winner discrepancy')
        collect(label,best,winner,total+end)
    for label,bank,labels in [('individuals',people[:,:-1],names[:-1]),
                              ('controls',added[:,groups['controls']],[terms[i] for i in groups['controls']])]:
        collect(label,old.verified_minimum(bank,w),labels[bank.mean(0).argmin()],len(labels))
    for name in ['redistribute/diagonal','aux886/ridge',*new[:-1]]:
        collect(name,w@people[:,names.index(name)],name,1)
    return records,omissions,points,dict(old=total,added=len(terms),field=total+len(groups['eligible']),
          expanded=total+len(terms)-1,donors=n,rows=len(rows),gap=gap,contributions=shares)

def run(root,pin):
    torch.set_num_threads(1)
    issue = previous.record(root/'issued.json',pin)
    code = {k:digest(REPO/k) for k in forms.CODE}
    require(__debug__ and code==issue['code'] and issue['study']==888 and
            issue['plan']==forms.PLAN and issue['previous']==forms.PREV,'Wrong issuance')
    folder = root.parent/'2026-12-19-systems-citrate-auxiliary-test'
    last = previous.record(folder/'scores/assessment.json',PARENT)
    older = root.parent/'2026-12-19-systems-citrate-joint-test'
    earlier = previous.record(older/'scores/assessment.json',last['prior'])
    panels,summary,omitted,points = {},[],[],[]
    for site in SITES:
        a,b,c,entry = assess(root,site,issue['sites'][site],last,earlier)
        panels[site] = entry
        summary.extend(a)
        omitted.extend(b)
        points.extend(c)
        print(site,entry['added'],entry['gap'],flush=True)
    decisions = {k:old.decision(summary,[k]) for k in ['field','expanded','previous','individuals','controls']}
    decisions['averaging'] = old.decision(summary,forms.CONTROLS[3:5])
    report = dict(study=888,plan=forms.PLAN,code=code,predictions=pin,prior=PARENT,panels=panels,
                  decisions=decisions,comparisons=len(summary),omissions=len(omitted),points=len(points))
    for label,rows in [('summary',summary),('omissions',omitted),('points',points)]:
        report[label+'_sha256'] = old.archive_csv(root/(label+'.csv.gz'),rows)
    receipt = root/'assessment.json'
    with receipt.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print('Saved',digest(receipt),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
