"""Private auxiliary immune-cell profiles. Only the four assigned tables are eligible."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scripts.transfer1084_review import indices

ASSIGN='6db110a60a5a3c94378537d11ac48afac96b34bbad2cb39e64cc2f50e3002be3'
STUDIES={949:(12,6),950:(12,12),951:(10,10),952:(10,10)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root,name,pin):
    assert __debug__ and digest(root/name)==pin
    for line in (root/name).read_text().splitlines():
        value,rel=line.split('  ',1)
        if digest(root/rel)!=value:
            raise ValueError(f'Changed {rel}')


def cell(i,name):
    if i==949 and name.endswith('-sup'):
        return False
    if i in (949,950) and name.endswith('-cells'):
        return True
    if i in (951,952) and '_plate' in name and name.split('_plate')[-1].isdigit():
        return True
    raise ValueError('Unexpected cell designation')


def matrix(header,rows,expected):
    order=indices(header)
    matches={}
    for row in rows:
        k=row[0]
        if len(row)!=len(header) or k in matches or expected.get(k)!=row[1].strip():
            raise ValueError('Unmatched or duplicate sample')
        matches[k]=row
    if set(matches)!=set(expected):
        raise ValueError('Missing record')
    def number(x):
        try:
            return float(x)
        except ValueError:
            return np.nan
    return np.array([[number(matches[k][j]) for j in order] for k in expected])


def recover(obj,header,rows,names,i=950):
    meta=obj['METABOLOMICS WORKBENCH']
    assert meta['STUDY_ID']==f'ST{i:06}' and meta['ANALYSIS_ID']==f'AN{i+609:06}'
    items=[r for r in obj['MS_METABOLITE_DATA']['Data'] if r['Metabolite'] in names]
    full={r['Metabolite']:r for r in items}
    assert len(items)==len(names)==len(full)
    for k in names:
        assert set(full[k])-{'Metabolite'}=={r[0] for r in rows}
        if k in header:
            assert header.count(k)==1
            j=header.index(k)
            if any((float(full[k][r[0]]) if i==950 else round(float(full[k][r[0]]),2))!=float(r[j]) for r in rows):
                raise ValueError('Formats conflict')
    return header[:2]+names,[r[:2]+[full[k][r[0]] for k in names] for r in rows]


def normalize(raw):
    keep=np.isfinite(raw).all(1)&(raw>=0).all(1)
    for i,j in [(1,4),(5,9),(10,16)]:
        keep&=(raw[:,i:j]>0).any(1)
    a,b,c=np.split(raw[keep],[4,9],axis=1)
    mass=c[:,1:].sum(1)/c.sum(1)
    def unit(v):
        return v/v.sum(1,keepdims=True)
    return keep,np.column_stack([unit(a),unit(b),mass]),unit(c[:,1:])


def weights(part,types):
    w=np.zeros(len(part))
    for k in np.unique(part):
        groups=np.unique(types[part==k])
        for g in groups:
            ix=(part==k)&(types==g)
            w[ix]=1/(len(groups)*ix.sum())
    return w/w.sum()


def collect(root,save=False):
    if not __debug__:
        raise ValueError('Assertions required')
    source=root.parent/'2026-12-22-expansion-1079'
    verify(root,'assignment.sha256',ASSIGN)
    verify(source,root/'catalog.sha256',digest(root/'catalog.sha256'))
    dest=root/'private'
    verify(root,'precision.sha256','9cf52072409f8a45d221bf2c4a2a442d938b99f2466e3f0faf937cda23d869c6')
    verify(root,'recovery.sha256','887869e5f96a34faa52fc293794e4ebd8f5a11c00cb879bc04a37704cb07237e')
    files={}
    members=[]
    used=set()
    for i,(catalog_n,selected) in STUDIES.items():
        study,analysis=f'ST{i:06}',f'AN{i+609:06}'
        def meta(name):
            return json.loads((source/'catalog'/(name+'.json')).read_bytes())
        summary=meta(study+'_summary')
        assert summary['study_id']==study and summary['institute']=='University of Kentucky'
        assert summary['species']=='Homo sapiens' and summary['license']=='CC BY-NC-ND'
        assert summary['version']=='1' and meta(study+'_analysis')['analysis_id']==analysis
        fields=list(meta(analysis+'_fields').values())
        assert all(z['study_id']==study and z['analysis_id']==analysis for z in fields)
        names=[z['metabolite_name'] for z in fields]
        records=list(meta(study+'_factors').values())
        assert all(r['study_id']==study for r in records)
        expected={r['local_sample_id']:r['factors'].strip() for r in records}
        registered={r['mb_sample_id'] for r in records}
        assert len(expected)==len(records)==len(registered)==catalog_n and not used&registered
        used.update(registered)
        use=np.array([cell(i,k) for k in expected])
        assert int(use.sum())==selected
        url='https://www.metabolomicsworkbench.org/rest/study/analysis_id/'+analysis+'/datatable'
        path=dest/(analysis+'.datatable')
        with path.open() as f:
            header,*rows=csv.reader(f,delimiter='\t')
        complete=dest/(analysis+'.mwtab')
        obj,=json.loads(complete.read_bytes())
        extra=dict(full_url=url.replace('/datatable','/mwtab'),full_sha256=digest(complete))
        if i!=950:
            assert normalize(matrix(header,rows,expected)[use])[0].sum()==0
        try:
            header,rows=recover(obj,header,rows,[names[j] for j in indices(names)],i)
        except ValueError as exc:
            files[study]=dict(analysis=analysis,url=url,sha256=digest(path),catalog=catalog_n,
                              selected=selected,valid=0,accepted=False,exclusion=str(exc),**extra)
            continue
        assert [header[j] for j in indices(header)]==[names[j] for j in indices(names)]
        raw=matrix(header,rows,expected)[use]
        keep,x,y=normalize(raw)
        accept=len(x)*2>=selected
        types=np.array(list(expected.values()))[use][keep]
        if accept:
            members.append((x,y,np.full(len(x),i),types))
        empty=np.column_stack([(raw[:,j:k]<=0).all(1) for j,k in [(1,4),(5,9),(10,16)]])
        files[study]=dict(analysis=analysis,url=url,sha256=digest(path),catalog=catalog_n,
                          selected=selected,valid=len(x),accepted=accept,
                          nonfinite=int((~np.isfinite(raw)).any(1).sum()),
                          negative=int((raw<0).any(1).sum()),empty=int(empty.any(1).sum()),
                          types=len(set(types)),**extra)
    x,y,part,types=[np.concatenate(z) for z in zip(*members,strict=True)]
    assert len(np.unique(np.c_[x,y],axis=0))==len(x)
    w=weights(part,types)
    receipt=dict(study=1091,role='auxiliary_training_only',assignment=ASSIGN,programs=1,
                 files=files,rows=len(x),code=digest(Path(__file__)))
    pin=root/'sources.json'
    if save:
        with pin.open('x') as out:
            json.dump(receipt,out,indent=2)
            out.write('\n')
        print(files,len(x),digest(pin))
    else:
        assert receipt==json.loads(pin.read_bytes())
    return x,y,w,part


if __name__=='__main__':
    collect(Path(sys.argv[1]).resolve(),True)
