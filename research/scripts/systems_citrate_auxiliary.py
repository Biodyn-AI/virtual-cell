"""886. Project additional three-, four- and five-carbon profiles into citrate channels."""
from pathlib import Path
import json
import sys

import numpy as np
from openpyxl import load_workbook
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor

from scripts import repeat_citrate_redistribution as base
from scripts import systems_citrate_joint as older
from scripts.repeat_citrate_proxy import combine,read_profile
from scripts.systems_citrate_joint_parent import digest,require,REPO,source,SITES

PLAN = 'e63fdf039e1370794a809dab79905781ecdbd75f4ff64359027645f191f7b5d8'
PROTO = 'docs/repeat_systems_citrate_auxiliary_plan.md'
VISIBLE = 'e722919ed0c16249e52120b84791017706e64a8ad4eae9eb7665f7b1a631163e'
CODE = ('scripts/systems_citrate_auxiliary.py','tests/test_systems_citrate_auxiliary.py',*older.CODE)
MODES = ['no_pair','no_pg','only_pg','rotated','square','ridge','rbf','trees']
NAMES = ['aux886/'+m for m in MODES]+['aux886']
SHEETS = dict(Kidney=('41586_2024','Tissue Isotopologues'),Michigan=('41586_2025','Patients'),
              Texas=('cd-23','13C Glc NSCLC'))
# All entries are zero-indexed starts in the signed data sheets.
LAYOUT = {
    'Michigan':{'pg':(18,4,'3PG/2PG'),'pep':(30,4,'Phosphoenolpyruvate'),
                'succinate':(95,5,'Succinate'),'akg':(81,6,'alpha-Ketoglutarate'),
                'serine':(212,4,'Serine')},
    'Texas':{'pg':(28,4,'3PG'),'pep':(32,4,'PEP'),'alanine':(44,4,'Alanine')},
    'Kidney':{'pg':(67,4,'3-Phosphoglycerate'),'succinate':(56,5,'Succinate'),
              'alanine':(15,4,'Alanine'),'serine':(22,4,'Serine')}}


def clean(row,width,scale):
    if any(isinstance(v,(bool,np.bool_)) for v in row):
        return np.eye(width)[0]
    return read_profile(row,width,scale)


def panel_inputs(root,site,ids,d,k,x):
    info = root.parent/'2026-12-17-citrate-proxy/visible.json'
    require(digest(info)==VISIBLE,'Changed 424 input ledger')
    receipt = json.loads(info.read_bytes())['panels'][site]
    archive = Path(receipt['archive'])
    prefix,sheet = SHEETS[site]
    book, = archive.glob(prefix+'*.xlsx')
    roster = archive/(site+'_inputs.npz')
    require(digest(book)==receipt['sheet'] and digest(roster)==receipt['bank'],'Unsigned raw inputs')
    with np.load(roster) as old:
        keys = old['ids'].tolist()
        index = [keys.index(i) for i in ids]
        require(len(set(keys))==len(keys) and len(set(index))==len(ids)==receipt['n'],'ID error')
        np.testing.assert_array_equal(k,old['kind'][index]=='tumor')
        np.testing.assert_array_equal(x,old['x'][index])
        np.testing.assert_array_equal(d,old['donors'][index])
    wb = load_workbook(book,read_only=True,data_only=True)
    table = wb[sheet]
    profiles = {}
    try:
        for name,(offset,n,expected) in LAYOUT[site].items():
            labels = ['m+'+str(i) for i in range(n)]
            if site=='Texas':
                lines = list(table.iter_rows(min_col=offset+1,max_col=offset+n,
                                              max_row=int(max(ids))+1,values_only=True))
                require(lines[0][0].strip()==expected,'Column shifted')
                found = list(lines[1])
                raw = [lines[i] for i in ids]
            else:
                start = offset-2 if site=='Michigan' else offset+1
                lines = list(table.iter_rows(min_row=start,max_row=offset+n,values_only=True))
                if site=='Michigan':
                    require(lines[0][0].strip()==expected,'Row shifted')
                    lines = lines[3:]
                else:
                    labels = [expected.lower()+' '+v for v in labels]
                found = [r[0] for r in lines]
                raw = [[r[i] for r in lines] for i in ids]
            require([v.strip().lower() for v in found]==labels,'Incorrect isotope order')
            profiles[name] = np.stack([clean(r,n,100. if site=='Michigan' else 1.) for r in raw])
    finally:
        wb.close()
    return profiles


def shares(x):
    heavy = x[:,1:]
    total = heavy.sum(1,keepdims=True)
    return np.divide(heavy,total,out=np.zeros_like(heavy),where=total>0)


def condense(a,b):
    """Sum the count from the retained two positions and the other four positions."""
    one = 2.*(a[:,1]+a[:,2])/3.
    two = a[:,3]+a[:,2]/3.
    q = np.zeros((len(a),7))
    for j,w in enumerate((a[:,0]+a[:,1]/3.,one,two)):
        q[:,j:j+5] += w[:,None]*b
    return shares(q)


def paired(values,valid,d,rows):
    """Only matched tumors are selected. All other rows of those donors are references."""
    reference = valid.copy()
    reference[rows] = False
    diff = np.zeros_like(values[rows])
    for key in np.unique(d[rows]):
        pool = reference & (d==key)
        if pool.any():
            use = (d[rows]==key)&valid[rows]
            diff[use] = values[rows[use]]-values[pool].mean(0)
    return values[rows]*valid[rows,None],diff


def inputs(x,g,extra,raw,d,k,rows,reference):
    np.testing.assert_array_equal(rows,np.flatnonzero(k & np.isin(d,np.unique(d[~k]))))
    require(np.isnan(reference[k]).all() and np.isfinite(reference[~k]).all(),'Masked labels required')
    a = combine(x[:,:4],extra[0])
    b = combine(x[:,4:9],extra[1])
    c = combine(g,extra[2])
    start = condense(a,b)
    fields = {}
    for key,p in raw.items():
        valid = p[:,1:].sum(1)>0
        if p.shape[1]==4:
            direction = condense(p,b)-start
        elif p.shape[1]==5:
            direction = condense(a,p)-start
        else:
            direction = np.pad(shares(p)-shares(c),((0,0),(0,1)))
            valid &= c[:,1:].sum(1)>0
        mass = p[:,1:].sum(1,keepdims=True)
        fields[key] = paired(direction*mass/(mass+.02),valid,d,rows)
    raw_inputs = np.column_stack([x,g,*extra,*raw.values(),*[shares(v) for v in raw.values()]])
    pair = paired(raw_inputs,np.ones(len(d),bool),d,rows)
    known = np.stack([reference[(d==t)&~k].mean(0) for t in d[rows]])
    return fields,np.column_stack([*pair,known,*[x for field in fields.values() for x in field]])

def conventional(x,train,residual,w):
    """Use the same inputs in generic weighted ridge, radial and tree regressions."""
    a,b = x[train],x[~train]
    mu = w@a
    scale = np.maximum(1.e-6,np.sqrt(w@((a-mu)**2)))
    a,b = [(z-mu)/scale for z in (a,b)]
    a,b = [np.clip(z,-5.,5.) for z in (a,b)]
    tree = ExtraTreesRegressor(n_estimators=96,max_features=.65,min_samples_leaf=2,
                               n_jobs=1,random_state=886)
    tree.fit(a,residual,sample_weight=w)
    z = np.vstack([a,b])
    kw = z@a.T/z.shape[1]
    dist = cdist(z,a,'sqeuclidean')
    radial = np.exp(-dist/max(1.e-6,np.median(dist[:len(a)])))
    def fit(kernel):
        kernel = kernel+1.
        coef = solve(kernel[:len(a)]+np.diag(.04/w),residual,assume_a='pos')
        return kernel[len(a):]@coef
    return [fit(kw),fit(radial),tree.predict(b)]


def blocks(bank,fields,mode,train,uniform):
    parts = [bank]
    for key,pair in fields.items():
        if (mode=='no_pg' and key=='pg') or (mode=='only_pg' and key!='pg'):
            continue
        for index,direction in enumerate(pair):
            if index and mode=='no_pair':
                continue
            scale = max(1.e-6,np.sqrt(uniform@(direction[train]**2).sum(1)))
            z = direction/scale
            piece = np.concatenate([.30*(z@base.H)[:,:,None],.15*z[:,None,:]*base.H[None]],axis=2)
            if mode=='rotated':
                piece[train] = np.roll(piece[train],1,axis=0)
            parts.append(piece*(.7 if index else 1.))
    return np.concatenate(parts,axis=2)


def fit(d,nested,outer,y,held,context):
    tr = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and np.unique(d[tr]).size>=3
            and not np.intersect1d(d[tr],d[held]).size and np.isnan(nested[held]).all()
            and np.isnan(y[held]).all() and np.isfinite(y[tr]).all(),'Incomplete donor masking')
    p = np.where(held[:,None,None],outer,nested)
    mass = p[:,0].sum(1)
    require(np.isfinite(p).all() and p.min()>=0 and mass.min()>0 and y[tr].min()>=0,
            'Invalid spectra')
    np.testing.assert_allclose(p.sum(2),np.tile(mass[:,None],(1,6)),rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(mass[tr],y[tr].sum(1),rtol=0.,atol=1.e-10)
    _,key,count = np.unique(d[tr],return_inverse=True,return_counts=True)
    uniform = 1./(count[key]*len(count))
    w = uniform*mass[tr]/(uniform@mass[tr])
    anchor = base.choice(p[tr],d[tr],y[tr])
    shares6 = p/mass[:,None,None]
    start = np.einsum('ijk,j->ik',shares6,anchor)
    r = y[tr]/mass[tr,None]-start[tr]
    unit = max(1.e-6,np.sqrt(uniform@(r*r).mean(1)))
    delta = shares6-shares6.mean(1,keepdims=True)
    scale = max(1.e-6,np.sqrt(uniform@(delta[tr]**2).sum((1,2))))
    bank = base.design(np.column_stack((delta.reshape(len(y),-1)/scale,np.full(len(y),.5))),'diagonal')
    fields,visible = context
    covariates = np.column_stack([visible,shares6.reshape(len(y),-1),start])
    controls = conventional(covariates,tr,r,w)
    corrections = []
    gradient = replay = 0.
    for mode in ['old',*MODES,'aux886']:
        if mode in MODES[-3:]:
            corrections.append(controls[MODES[-3:].index(mode)])
            continue
        x = bank if mode=='old' else blocks(bank,fields,mode,tr,uniform)
        b,g,h = base.solve_fit(x[tr],r/unit,w,.25,mode=='square',mode=='aux886')
        gradient,replay = max(gradient,g),max(replay,h)
        corrections.append(unit*(x[held]@b))
    pred = np.stack([mass[held,None]*base.project(start[held]+shift) for shift in corrections])
    return pred,dict(anchor=anchor.tolist(),gradient=gradient,replay=replay)

def panel(root,site,parent,receipt,chain):
    d,k,m,_,truth,roster,_,visible,people,rows = parent.inspect_site(site,chain)
    x,_,_,g,extra = visible
    ids = chain[-2].aligned(site,chain[-1])[5]
    raw = panel_inputs(root,site,ids,d,k,x)
    reference = np.full_like(truth,np.nan)
    reference[~k] = truth[~k]
    context = inputs(x,g,extra,raw,d,k,rows,reference)
    info = receipt['sites'][site]
    archive = parent.ROOT/(site+'_pred.npz')
    require(roster==info['roster'] and digest(archive)==info['pred'],'Different held people')
    with np.load(archive) as src:
        require(src['ingredients'].tolist()==parent.INGREDIENTS and str(src['roster'])==roster,
                'Wrong forecast order')
        np.testing.assert_array_equal(src['rows'],rows)
        nested,outer = src['training'],src['outer']
        pairs = src['weights'][:,src['names'].tolist().index('cancel/pair')]
    folder = root.parent/'2026-12-18-citrate-543'
    require(digest(folder/'issued.json')=='fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88',
            'Original correction changed')
    baseline = json.loads((folder/'issued.json').read_bytes())['sites'][site]
    path = folder/(site+'_pred.npz')
    require(digest(path)==baseline['pred'] and roster==baseline['roster'],'Invalid baseline')
    with np.load(path) as src:
        np.testing.assert_array_equal(src['rows'],rows)
        original = src['pred'][src['names'].tolist().index('redistribute/diagonal')]
    np.testing.assert_array_equal(np.unique(d[rows]),people)
    out = np.full((len(NAMES),len(rows),6),np.nan)
    checks = []
    for i,person in enumerate(people):
        held = d[rows]==person
        masked = np.full((len(rows),6),np.nan)
        masked[~held] = truth[rows[~held]]
        p,check = fit(d[rows],nested[i],outer,masked,held,context)
        np.testing.assert_array_equal(check['anchor'],pairs[i])
        gap = np.max(abs(p[0]-original[held]))
        require(gap<1.e-10,'Failed same-channel replay')
        out[:,held] = p[1:]
        checks.append(dict(index=i,n=int(held.sum()),baseline_gap=float(gap),**check))
    require(np.isfinite(out).all() and out.min()>=0 and np.max(abs(out.sum(2)-m[rows]))<1.e-12,
            'Invalid predicted composition')
    datafile = root/(site+'_pred.npz')
    with datafile.open('xb') as f:
        np.savez(f,pred=out,names=NAMES,rows=rows,roster=roster)
    keyfile = root/(site+'_visible.npz')
    with keyfile.open('xb') as f:
        np.savez(f,ids=ids,rows=rows,**raw)
    coverage = {key:dict(available=int((q[rows,1:].sum(1)>0).sum()),
                         reference=int((q[~k,1:].sum(1)>0).sum())) for key,q in raw.items()}
    return dict(roster=roster,rows=len(rows),donors=len(people),checks=checks,file=digest(datafile),
                coverage=coverage,reference_rows=int((~k).sum()),inputs=digest(keyfile))


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    lock = {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}
    require(lock=={**code,PROTO:PLAN} and digest(REPO/PROTO)==PLAN,'Unexpected program')
    parent,receipt,chain = source(root.parent,'fits')
    panels = {}
    for site in SITES:
        panels[site] = panel(root,site,parent,receipt,chain)
        print(site,panels[site]['coverage'],flush=True)
    require(code=={k:digest(REPO/k) for k in CODE} and sum(v['rows'] for v in panels.values())==212,
            'Changed program or roster')
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(study=886,plan=PLAN,code=code,methods=NAMES,parent=older.prior.RELEASE,
                       visible=VISIBLE,sites=panels),out,indent=2,allow_nan=False)
    print('Issued',digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
