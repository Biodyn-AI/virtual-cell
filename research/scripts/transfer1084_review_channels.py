"""Explain the M+2 contribution in existing 1084 forecasts without fitting."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import transfer1084_review as review


def effects(x,s):
    # After conditioning on a labeled product, both fractions are linear
    # fractional in s with common denominator u+v-suv. Subtract at s=1.
    a1=2*(x[:,1]+x[:,2])/3
    a2=x[:,2]/3+x[:,3]
    b1,b2=x[:,5],x[:,6]
    u,v=a1+a2,x[:,5:9].sum(1)
    factor=(s-1)/((u+v-u*v)*(u+v-s*u*v))
    double=factor*u*v*(u+v)
    cross=a1*b1-a2*v-b2*u
    m2=x[:,9]*factor*((a2+b2)*u*v+cross*(u+v))
    return double,m2


def explain(root,path):
    audit=json.loads(Path('results/transfer1084_review.json').read_bytes())
    issued=Path('results/transfer1084_issued.json')
    assert review.digest(issued)==review.PINS['issued']
    booked=json.loads(issued.read_bytes())['studies']
    columns=['double_given_label_change','scale_m2','residual_m2','hybrid_m2_bias',
             'rival_m2_bias','hybrid_minus_rival_m2_loss','hybrid_minus_rival_loss']
    output={}
    for lab in ['Kentucky','Wistar']:
        samples={}
        rival=audit['panels'][lab][0]['best']
        counts={}
        for sid,meta in booked.items():
            if meta['site']!=lab:
                continue
            table=root/'tracer'/(review.STUDIES[sid][1]+'.datatable')
            bank=root/'tracer'/(sid+'.npz')
            assert review.digest(table)==meta['sha256'] and review.digest(bank)==meta['predictions']
            # Cross-check using the original loader after the independent replay.
            from scripts.score1084 import load
            x,y,g,_=load(root,sid,table)
            with np.load(bank,allow_pickle=False) as archive:
                p=dict(archive)
            plain,c,s=review.chem(x)
            d,m=effects(x,s)
            np.testing.assert_allclose(m,p['constrained'][:,1]-p['plain'][:,1],atol=1.e-14,rtol=0.)
            np.testing.assert_allclose(plain,p['plain'],atol=1.e-14,rtol=0.)
            np.testing.assert_allclose(c,p['constrained'],atol=1.e-14,rtol=0.)
            assert rival==('plain' if lab=='Kentucky' else 'uniform-0.25-plain')
            reference=p['plain'] if rival=='plain' else (p['uniform']+3*p['plain'])/4
            z=p[review.TRIAL]
            loss=(abs(z-y)-abs(reference-y))/2
            panel=np.column_stack([d,m,z[:,1]-c[:,1],z[:,1]-y[:,1],reference[:,1]-y[:,1],
                                    loss[:,1],loss.sum(1)])
            mean,drops=review.balance(panel,g)
            samples[sid]=(mean,drops)
            counts[sid]=dict(n=len(y),double_down=int((d<0).sum()),scale_m2_up=int((m>0).sum()),
                             correction_m2_down=int((panel[:,2]<0).sum()),mean=dict(zip(columns,mean)))
        _,_,point=next(review.cases(samples))
        expected=audit['panels'][lab][0]
        assert abs(point[-1]-(expected['loss']-expected['best_loss']))<1.e-12
        omitted=np.array([v for sid,condition,v in review.cases(samples) if sid])
        output[lab]=dict(fixed_rival=rival,studies=counts,mean=dict(zip(columns,point)),
                         omission_ranges=dict(zip(columns,np.array([omitted.min(0),omitted.max(0)]).T.tolist())))
        print(lab,len(omitted),rival)
    with path.open('x') as out:
        json.dump(output,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    explain(*map(Path,sys.argv[1:]))
