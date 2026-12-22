"""Score a single frozen p27 nominee with paired, nested cluster uncertainty and reselected competitors."""
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata, spearmanr
from repeat_p21_barr_issue import remote
from repeat_p21_cross_sectional_score import setup_ranks, bootstrap_correlations, verify_kumo
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

NOMINEE='intact_blend'


def freeze(folder,nominee=NOMINEE,count=101,target='p27',extra_files=('profiles.npz','kinetic_verification.json')):
    files={};roster=None
    for site in ('unc','cambridge'):
        sets=folder/(site+'_packets.json')
        kits=json.loads(sets.read_text())['packets']
        pooled=site+'_pooled'
        with np.load(folder/(pooled+'_packet.npz')) as b:
            ids,train=b['ids'],b['train_ids']
        index={v:i for i,v in enumerate(ids)}
        names=[];values=[]
        saved=folder/(site+'_conventional.npz')
        def check(path,expected):
            meta=json.loads(path.with_suffix('.json').read_text())
            if digest(path)!=meta['output'] or meta['packet']!=expected or meta['query_'+target+'_read']:
                raise ValueError('Different issued file '+str(path))
            for p in (path,path.with_suffix('.json')):files[str(p.relative_to(folder))]=digest(p)
        check(saved,kits[pooled])
        with np.load(saved) as b:
            np.testing.assert_array_equal(b['ids'],ids);np.testing.assert_array_equal(b['train_ids'],train)
            names.extend(b['names'].tolist());values.extend(b['values'].T)
        for tag in ('local','pooled'):
            subsets={k:v for k,v in kits.items() if (k==pooled)==(tag=='pooled')}
            for engine in ('kumo_medium','tabicl'):
                issued=np.full((len(ids),2),np.nan);covered=np.zeros(len(ids),int);cols=None
                for label,sha in subsets.items():
                    p=folder/(label+'_packet.npz')
                    if digest(p)!=sha:raise ValueError(label)
                    bank=folder/'public'/(label+'_'+engine+'.npz');check(bank,sha)
                    with np.load(bank) as a,np.load(p) as context:
                        np.testing.assert_array_equal(a['ids'],context['ids'])
                        np.testing.assert_array_equal(a['train_ids'],context['train_ids'])
                        rows=[index[v] for v in a['ids']]
                        now=a['names'].tolist();v=a['values']
                        if cols is not None and cols!=now:raise ValueError('Public columns differ')
                        cols=now
                        if engine=='kumo_medium':
                            raw=a['quantiles']
                            if raw.shape!=(len(rows),999):raise ValueError('Missing genuine published quantiles')
                            verify_kumo(raw,v[:,now.index('kumo_medium/median')],v[:,now.index('kumo_medium/quantile_average')])
                        issued[rows]=v;covered[rows]+=1
                    for part in (p,p.with_suffix('.json')):files[part.name]=digest(part)
                if np.any(covered!=1) or not np.isfinite(issued).all():raise ValueError(tag+' '+engine)
                names.extend(tag+'_'+n for n in cols);values.extend(issued.T)
        if len(set(names))!=count or nominee not in names or (roster is not None and names!=roster):raise ValueError('Incomplete competitor field')
        roster=names
        dest=folder/(site+'_frozen.npz')
        save_npz(dest,dict(ids=ids,names=np.array(names),values=np.column_stack(values)))
        for p in [dest,sets,folder/(site+'_calibration.npz'),folder/(site+'_calibration.json')]:files[p.name]=digest(p)
    for name in ('registration.md','source_restore.json',*extra_files):
        files[name]=digest(folder/name)
    for p in (folder/'public').glob('group_*.json'):
        group=json.loads(p.read_text());guard=p.parent/group['guard']
        if not guard.is_file() or json.loads(guard.read_text())['status']!=0:raise ValueError('Unverified grouped public inference')
        for extra in (p,guard):files[str(extra.relative_to(folder))]=digest(extra)
    save_json(folder/'issue_manifest.json',dict(files=files,nominee=nominee,methods=roster,held_values_read=0))


def cell_weights(fields,count,rng):
    # Repeating a field yields an independent within-field sample for each repeat.
    levels,inverse=np.unique(fields,return_inverse=True)
    total=len(levels)
    field_counts=rng.multinomial(total,np.full(total,1./total),size=count)
    weights=np.zeros((count,len(fields)),int)
    for j in range(total):
        cells=np.flatnonzero(inverse==j);k=len(cells)
        for copies in np.unique(field_counts[:,j]):
            if not copies:continue
            draws=np.flatnonzero(field_counts[:,j]==copies)
            weights[np.ix_(draws,cells)]=rng.multinomial(k*int(copies),np.full(k,1./k),size=len(draws))
    return weights


def well_metrics(y,v,fields,rng,count):
    yr=setup_ranks(y);xs=[setup_ranks(col) for col in v.T]
    if len(yr[1])<2:raise ValueError('Constant target in an entire measured well')
    rho=bootstrap_correlations(np.ones((1,len(y)),int),yr,xs)[0]
    # Check every reported point rank via an independent conventional implementation.
    independent=np.array([spearmanr(y,col).statistic if np.ptp(col)>0 else 0. for col in v.T])
    np.testing.assert_allclose(rho,independent,atol=2e-13)
    pct=(rankdata(y)-.5)/len(y)
    i,j=np.triu_indices(len(y),1)
    summary=dict(spearman=rho,mae=abs(v-pct[:,None]).mean(axis=0),
                 concordance=.5+.5*(np.sign(y[i]-y[j])[:,None]*np.sign(v[i]-v[j])).mean(axis=0))
    def sample(n):
        return bootstrap_correlations(cell_weights(fields,n,rng),yr,xs)
    return (sample(count) if count else sample),summary


def hierarchy(groups,rng,balanced,count=20):
    # Each time a well is selected, draw an independent field/cell bootstrap for it.
    levels=sorted({key for key,_ in groups}) if balanced else ['all']
    out=None
    for level in levels:
        wells=[fn for key,fn in groups if not balanced or key==level]
        n=len(wells)
        selection=rng.integers(n,size=(count,n))
        for index,fn in enumerate(wells):
            draw=np.nonzero(selection==index)[0]
            if not len(draw):continue
            block=fn(len(draw))
            if out is None:out=np.zeros((count,block.shape[1]))
            np.add.at(out,draw,block/(n*len(levels)))
    return out


def evaluate_arrays(y,v,wells,lines,fields,names,site,count,tail,nominee='intact_blend',family=99):
    rng=np.random.default_rng(99101 if site=='unc' else 99103)
    groups=[];metric=[];keys=[];cohorts=[]
    for well in np.unique(wells):
        w=(wells==well)&np.isfinite(y)
        if w.sum()<2:continue
        level=np.unique(lines[w])
        if len(level)!=1:raise ValueError('Multiple lines in physical well')
        sampler,stat=well_metrics(y[w],v[w],fields[w],rng,0)
        groups.append((level[0],sampler));metric.append(stat);keys.append(str(well));cohorts.append(level[0])
    if not groups:raise ValueError('No eligible observations')
    numerator=names.index(nominee);ref=np.arange(len(names))!=numerator
    draws=[]
    for begin in range(0,count,64):
        sample=hierarchy(groups,rng,site=='cambridge',min(64,count-begin))
        draws.append(sample[:,numerator]-sample[:,ref].max(axis=1) if tail else sample)
    if tail:
        gap=np.concatenate(draws);threshold=.05/(family*(family+1))
        return dict(n=count,threshold=threshold,p_nonpositive=float((1+(gap<=0).sum())/(1+count)),lower=float(np.quantile(gap,threshold)))
    draws=np.vstack(draws)
    weights=np.full(len(keys),1/len(keys))
    if site=='cambridge':
        for level in np.unique(cohorts):
            mask=np.asarray(cohorts)==level;weights[mask]=1/(len(np.unique(cohorts))*mask.sum())
    points={k:weights@np.array([row[k] for row in metric]) for k in ('spearman','mae','concordance')}
    rho=points['spearman'];rivals=np.flatnonzero(ref);strong=rivals[rho[ref].argmax()]
    bounds=np.quantile(draws,[.025,.975],axis=0)
    gains=np.quantile(draws[:,numerator,None]-draws,[.025,.975],axis=0)
    report={}
    for j,name in enumerate(names):
        report[name]=dict(spearman=float(rho[j]),rank=int(1+(rho>rho[j]+1e-13).sum()),
            pearson_of_ranks_95=bounds[:,j].tolist(),nominee_minus_method=float(rho[numerator]-rho[j]),
            nominee_minus_method_95=gains[:,j].tolist(),mae=float(points['mae'][j]),concordance=float(points['concordance'][j]))
    detail={}
    for well,line,entry in zip(keys,cohorts,metric):
        sel=wells==well;meas=sel&np.isfinite(y)
        detail[well]=dict(line=str(line),enrolled=int(sel.sum()),measured=int(meas.sum()),fields=len(set(fields[meas])),
                          **{k:a.tolist() for k,a in entry.items()})
    return dict(nominee=nominee,rank=report[nominee]['rank'],spearman=float(rho[numerator]),
                strongest=names[strong],gap=float(rho[numerator]-rho[strong]),
                reselected_95=np.quantile(draws[:,numerator]-draws[:,ref].max(axis=1),[.025,.975]).tolist(),
                methods=report,names=names,wells=detail,replicates=count)


def receive(folder,site,adapter,tail,supplement=None,nominee=NOMINEE,family=99):
    issue=folder/'issue_manifest.json';witness=json.loads((folder/'issue_restore.json').read_text())
    if digest(issue)!=witness['issue_manifest']:raise ValueError('Unverified frozen forecasts')
    expected=json.loads(issue.read_text())['files'];bank=folder/(site+'_frozen.npz');end=folder/(site+'_held.npz')
    receipt=json.loads(end.with_suffix('.json').read_text())
    if digest(bank)!=expected[bank.name] or digest(end)!=receipt['output'] or receipt['release']!=witness['release_sha256']:
        raise ValueError('Changed observations or predictions')
    roster=folder/(site+'_roster.npz')
    if digest(roster)!=witness['rosters'][site]:raise ValueError('Changed cohort')
    with np.load(roster) as r,np.load(bank) as b,np.load(end) as a:
        ids=b['ids'];original={v:i for i,v in enumerate(r['ids'])};lab={v:i for i,v in enumerate(a['ids'])}
        if len(original)!=len(r['ids']) or len(lab)!=len(a['ids']):raise ValueError('Duplicated physical cell')
        ix=[original[v] for v in ids];iy=[lab[v] for v in ids]
        if np.any(r['role'][ix]!='held'):raise ValueError('Calibration cell in test set')
        values=b['values'];names=b['names']
        if supplement is not None:
            outside=supplement/(site+'_models.npz')
            receipt=json.loads((supplement/'issue_restore.json').read_text())
            if digest(outside)!=receipt['forecasts'][site]:raise ValueError('Different supplemental forecast')
            with np.load(outside) as extra:
                np.testing.assert_array_equal(ids,extra['ids'])
                names=np.r_[names,extra['names']];values=np.column_stack([values,extra['values']])
            if len(set(names))!=133:raise ValueError('Unexpected independent biological field')
        packet=io.BytesIO()
        np.savez_compressed(packet,y=a['observed'][iy],v=values,wells=r['wells'][ix],lines=r['lines'][ix],
                            fields=r['fields'][ix],names=names)
    lib=Path(__file__).with_name('repeat_p21_cross_sectional_score.py').read_text()
    shared=lib[lib.index('def setup_ranks('):lib.index('def inspect_site(')]
    code=Path(__file__).read_text()
    program='import io,json,sys\nimport numpy as np\nfrom scipy.stats import rankdata,spearmanr\n'+shared+code[code.index('def cell_weights('):code.index('def receive(')]
    count=1_048_576 if tail else 4096
    program+=f"\nwith np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as b:\n answer=evaluate_arrays(b['y'],b['v'],b['wells'],b['lines'],b['fields'],b['names'].tolist(),{site!r},{count},{tail!r},{nominee!r},{family})\nprint(json.dumps(answer,allow_nan=False))"
    for attempt in range(5):
        try:
            answer=json.loads(remote(adapter,program,packet.getvalue()));break
        except subprocess.CalledProcessError as error:
            if error.returncode!=255 or attempt==4:raise
            time.sleep(20)
    destination=folder if supplement is None else supplement
    dst=destination/(site+('_familywise.json' if tail else '_estimates.json'))
    save_json(dst,answer)


def score(folder,adapter,nominee=NOMINEE,family=99,method_count=101):
    for site in ('unc','cambridge'):
        if not (folder/(site+'_estimates.json')).exists():receive(folder,site,adapter,False,nominee=nominee,family=family)
    reports={s:json.loads((folder/(s+'_estimates.json')).read_text()) for s in ('unc','cambridge')}
    tail=all(row['gap']>1e-13 for row in reports.values())
    if tail:
        for site in reports:
            if not (folder/(site+'_familywise.json')).exists():receive(folder,site,adapter,True,nominee=nominee,family=family)
    files={}
    for site in reports:
        for suffix in ['held.npz','held.json','estimates.json']+(['familywise.json'] if tail else []):
            path=folder/(site+'_'+suffix);files[path.name]=digest(path)
    save_json(folder/'held_results.json',dict(family=family,nominee=nominee,issue=digest(folder/'issue_manifest.json'),
              methods=method_count,files=files,registered_tail_applied=tail,groups=reports))


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(Path(sys.argv[2]))
    elif sys.argv[1]=='score':score(Path(sys.argv[2]),Path(sys.argv[3]))
    else:raise ValueError(sys.argv[1])
