"""Historical p21 comparison using the published transcription and translation equations."""
import inspect
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from repeat_p21_probability109 import LEVELS,empirical_errors
from repeat_p21_probability109_issue import SOURCE,checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_p21_paired_radiation_model import p53_future,unit
from repeat_p53_feedback import scales
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

HORIZON=6


def transfer(alpha,mu,duration):
    """Exact RNA/protein flow while the ratio of transcription to basal decay is constant."""
    a=np.exp(-alpha*duration);r=np.exp(-mu*duration)
    if abs(alpha-mu)<1e-10:carry=mu*duration*r
    else:carry=mu*r*np.expm1((mu-alpha)*duration)/(mu-alpha)
    return np.array([[a,0,1-a],[carry,r,1-r-carry],[0,0,1.]])


def square_wave(hours,alpha=.265,mu=.2546,ka=4.9,beta=14.937,amp=60.,duration=2.75,period=5.5):
    """Original normalized system, native square pulses beginning at the damage clock."""
    y=np.ones(3);clock=0.;returned=[]
    edges=sorted({*map(float,hours),*[v for k in range(int(max(hours)//period)+2) for v in (k*period,k*period+duration) if v<=max(hours)]})
    table={0.:y[:2].copy()};induction=beta*amp**1.8/(ka**1.8+amp**1.8)
    for endpoint in edges:
        if endpoint<=clock:continue
        middle=(clock+endpoint)/2;y[2]=1+induction*(middle%period<duration)
        y=transfer(alpha,mu,endpoint-clock)@y;table[endpoint]=y[:2].copy();clock=endpoint
    for hour in hours:returned.append(table[float(hour)])
    return np.array(returned)


def native_period_mean(pulse,alpha,mu,ka,beta,amp,duration,period):
    """Published equation 13, an independent integral check on the differential equations."""
    response=beta*amp**1.8/(ka**1.8+amp**1.8)
    fast=alpha*np.expm1(mu*duration)*np.exp(-pulse*mu*period)/((mu-alpha)*mu*period)
    slow=mu*np.expm1(alpha*duration)*np.exp(-pulse*alpha*period)/((mu-alpha)*alpha*period)
    return 1+response*(duration/period+fast-slow)


def affine(z,shape):
    """Convert a model's fold-change curve to each trace's native scale using only its past."""
    shape=np.asarray(shape)
    if shape.ndim==1:shape=np.broadcast_to(shape,(len(z),len(shape)))
    train=shape[:,:z.shape[1]];c=train-train.mean(1,keepdims=True)
    coef=np.maximum(0,(c*(z-z.mean(1,keepdims=True))).sum(1)/np.maximum(1e-12,(c*c).sum(1)))
    return coef*(shape[:,-1]-shape[:,z.shape[1]-1])/scales(z)


def kalman(z,drive,alpha,mu,process,measurement,return_risk=False):
    """Assimilate optical protein into RNA, protein and slowly varying basal production."""
    T=transfer(alpha,mu,1.);effect=T[:,2].copy();effect[2]=0
    covariance=np.diag([1.,measurement**2,1.])
    states=np.repeat(z[:,:1],3,axis=1);risk=np.zeros(len(z))
    Q=np.diag([process**2,0.,process**2]);R=measurement**2
    for j in range(1,drive.shape[1]):
        states=states@T.T+drive[:,j-1,None]*effect
        if j<z.shape[1]:
            covariance=T@covariance@T.T+Q;innovation=z[:,j]-states[:,1]
            variance=covariance[1,1]+R;gain=covariance[:,1]/variance
            states+=innovation[:,None]*gain;covariance-=np.outer(gain,covariance[1].copy())
            risk+=np.log(variance)+innovation**2/variance
    pred=states[:,1]-z[:,-1]
    return (pred,risk) if return_risk else pred


def historical(z,p53,templates):
    hours=np.arange(1,z.shape[1]+HORIZON+1);n=z.shape[1]
    normalized=(z-z.min(1)[:,None])/scales(z)[:,None]
    published=square_wave(hours)[:,1]
    out={'published_square_affine':affine(z,published)}
    measured=unit(p53);archived=np.median(templates,axis=0)
    # This branch tests an adaptation to measured fluorescence. The original paper
    # supplies a square-wave p53 concentration and two first-order kinetic rates.
    curves={'source_template':np.broadcast_to(archived,z.shape),'paired_observed':measured,
            'constant':np.zeros_like(z),'shuffled':np.roll(measured,1,axis=0)}
    for kind,u in curves.items():
        continued=np.column_stack([u,p53_future(u)])
        # 60 nM is the source paper's worked example. Converting unit-scaled p53
        # fluorescence to that amplitude is an explicit observation-model assumption.
        a=(60*np.maximum(continued,0))**1.8
        hill=a/(4.9**1.8+a)
        states=np.ones((len(z),3));original=[]
        flow=transfer(.265,.2546,1.)
        for t in range(len(hours)):
            states[:,2]=1+14.937*hill[:,t];states=states@flow.T;original.append(states[:,1].copy())
        out[kind+'_affine']=affine(z,np.stack(original,axis=1))
        models=[];loss=[]
        for process in (.015,.07,.25):
            for measurement in (.05,.18):
                for amplitude in ((0.,) if kind=='constant' else (.15,.5,1.5)):
                    pred,risk=kalman(normalized,amplitude*hill,.265,.2546,process,measurement,True)
                    models.append(pred);loss.append(risk)
        loss=np.stack(loss);w=np.exp(-.5*(loss-loss.min(0)))
        out[kind+'_assimilated']=(w*np.stack(models)).sum(0)/w.sum(0)
    # The same likelihood rule selects process and measurement noise in a
    # conventional smooth-level/trend Kalman filter, using no labeled future cells.
    local=[];loss=[];T=np.array([[1.,1.],[0.,1.]])
    for process in (.015,.07,.25):
        for measurement in (.05,.18):
            state=np.column_stack([normalized[:,0],np.zeros(len(z))]);cov=np.diag([measurement**2,1.]);risk=np.zeros(len(z))
            for j in range(1,len(hours)):
                state=state@T.T
                if j<n:
                    cov=T@cov@T.T+np.diag([0.,process**2]);dev=normalized[:,j]-state[:,0]
                    var=cov[0,0]+measurement**2;gain=cov[:,0]/var
                    state+=dev[:,None]*gain;cov-=np.outer(gain,cov[0].copy());risk+=np.log(var)+dev**2/var
            local.append(state[:,0]-normalized[:,-1]);loss.append(risk)
    loss=np.stack(loss);w=np.exp(-.5*(loss-loss.min(0)));out['local_linear']=(w*np.stack(local)).sum(0)/w.sum(0)
    return out


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53';f=root/'p21_historical_driver_diagnosis'
    folder=f/'published';old=root/'p21_paired_5gy';stage=root/'p21_probability109';source=folder/'europe.xml'
    doc=ET.parse(source);table=doc.find('.//table-wrap/table')
    p21=next([''.join(c.itertext()).strip() for c in r] for r in table.findall('.//tr') if ''.join(r[0].itertext()).strip()=='p21')
    if not all(token in field for token,field in zip(('0.265','0.2546','4.9','14.937'),p21[2:])):raise ValueError('Different published parameters')
    if not all(doc.find(".//disp-formula[@id='%s']"%ident) is not None for ident in ('fba270026-disp-0005','fba270026-disp-0006')):raise ValueError('Missing source equations')
    conv=json.loads((stage/'conventional.json').read_text());source_manifest=json.loads((old/'issue_manifest.json').read_text())['files']
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    worker="import numpy as np,sys,io\nHORIZON=6\n"
    worker+='\n'.join(inspect.getsource(v) for v in (scales,unit,p53_future,transfer,square_wave,affine,kalman,historical))
    worker+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:out=historical(b['z'],b['p53'],b['templates']);out['ids']=b['ids']
s=io.BytesIO();np.savez_compressed(s,**out);sys.stdout.buffer.write(s.getvalue())
"""
    with np.load(checked(stage/'conventional/training.npz',conv['training'])) as b:
        keep=b['site']<2;templates=b['templates'];site=b['site'][keep];fold=b['fold'][keep];y=b['y'][keep];ids=b['ids'][keep]
    sources={};models={};receiving=[]
    for j,g in enumerate(SOURCE):
        path=checked(old/(g+'_early.npz'),source_manifest[g+'_early.npz']);dest=folder/(g+'_issued.npz')
        if not dest.exists():
            with np.load(path) as b:packet=stream_packet(z=b['early'],p53=b['upstream'],ids=b['ids'],templates=templates)
            raw=remote(adapter,worker,'issue',packet)
            with np.load(io.BytesIO(raw)) as r:save_npz(dest,{k:r[k] for k in r.files})
        with np.load(dest) as b:
            np.testing.assert_equal(b['ids'],ids[site==j])
            for k in b.files:
                if k!='ids':models.setdefault(k,[]).append(b[k])
        with np.load(checked(stage/'conventional'/(g+'.npz'),conv['groups'][g]['output'])) as b:receiving.append(b['receiving_boost'])
        sources[g]=dict(earlier=digest(path),bank=digest(dest))
    losses={}
    for k,p in models.items():
        absolute=np.repeat(np.concatenate(p)[:,None],9,axis=1);pred=empirical_errors(absolute,y,site,fold)
        residual=y[:,None]-pred;losses[k]=np.maximum(residual*LEVELS,residual*(LEVELS-1)).mean(1)
    residual=y[:,None]-np.concatenate(receiving);losses['receiving_quantile_boost']=np.maximum(residual*LEVELS,residual*(LEVELS-1)).mean(1)
    for j,g in enumerate(SOURCE):
        keep=(site==j)&np.isfinite(y);rng=np.random.default_rng(109_2026)
        sources[g]['mean_pinball']={k:float(v[keep].mean()) for k,v in losses.items()}
        comps={}
        for on,off in [('source_template_assimilated','constant_assimilated'),('paired_observed_assimilated','constant_assimilated'),
            ('paired_observed_assimilated','shuffled_assimilated'),('source_template_assimilated','local_linear'),
            ('source_template_assimilated','receiving_quantile_boost'),('published_square_affine','receiving_quantile_boost')]:
            diff=(losses[off]-losses[on])[keep];draw=np.concatenate([diff[rng.integers(len(diff),size=(64,len(diff)))].mean(1) for _ in range(32)])
            comps[on+'_over_'+off]=dict(gain=float(diff.mean()),cell_95=np.quantile(draw,[.025,.975]).tolist())
        sources[g]['comparisons']=comps
    clocks=np.linspace(0,16.5,3301);response=square_wave(clocks,.27,.7916,12.3,6.898,60.,.37*5.5)[:,1]
    means=[float(np.trapz(response[k*1100:(k+1)*1100+1],clocks[k*1100:(k+1)*1100+1])/5.5) for k in range(3)]
    equation=[float(native_period_mean(i,.27,.7916,12.3,6.898,60.,.37*5.5,5.5)) for i in (1,2,3)]
    np.testing.assert_allclose(means,equation,atol=2e-7)
    steady=1+.37*6.898*60**1.8/(12.3**1.8+60**1.8)
    np.testing.assert_allclose(steady,3.41,atol=.006)
    report=dict(paper='10.1096/fba.2024-00220',paper_sha256=digest(source),paper_table=p21,published_mdm2_reference=[2.63,3.30,3.40],
       reconstructed_mdm2_period_means=means,equation13_period_means=equation,published_steady=3.41,computed_steady=steady,
       numerical_reference_discrepancy='Equations 4/5 and 13 agree; the three transient means printed in the worked MDM2 example differ under its stated constants.',source=digest(Path(__file__)),groups=sources,receiving_endpoints=0,
       original='Normalized equations 4 and 5, square-wave reference, p21-specific RNA/protein decay rates and binding/induction values.',
       adapted='Measured/inferred driver and Kalman assimilation are project-specific extensions.')
    save_json(folder/'historical_results.json',report);return report


if __name__=='__main__':print(json.dumps(run(*(Path(p).resolve() for p in sys.argv[1:3])),indent=2))
