"""Fit Frejno calibration corrections on calibration donors only."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import linalg
from multitask_protein import bootstrap
from superiority_protein import normalized_pilots
from superiority_protein_external import calibrate


CANDIDATES=('transfer_stack','previous_specialist','augmented_direct_stack','ridge_tissue_a4',
            'gaussian_2_a1','rankx_normy_interaction_5_latent48')


def geometry(x,q,p,pq,t,qt):
    x,q=normalized_pilots(x,q,False)
    p,pq=normalized_pilots(p,pq,False)
    def gaussian(a,b):
        g=a@a.T/a.shape[1]; between=b@a.T/a.shape[1]
        dist=np.maximum(0,np.diag(g)[:,None]+np.diag(g)-2*g)
        qdist=np.maximum(0,np.mean(b*b,axis=1)[:,None]+np.diag(g)-2*between)
        width=max(1e-8,np.median(dist[np.triu_indices(len(a),1)]))
        return np.exp(-dist/width), np.exp(-qdist/width)
    k,kq=gaussian(x,q);s,sq=gaussian(p,pq)
    return (k+s+(t[:,None]==t))/3,(kq+sq+(qt[:,None]==t))/3


def adjusted(x,q,p,pq,y,t,qt):
    # Evaluate a zero correction with identical calibration inputs as a matched ablation.
    base=calibrate(p,y,pq)
    mean=np.nanmean(y,axis=0)
    local=calibrate(p,y,p)
    k,kq=geometry(x,q,p,pq,t,qt)
    residual=np.nan_to_num(y-local)/np.maximum(.3,np.isfinite(y).mean(0))
    content=np.nan_to_num(y-mean)/np.maximum(.3,np.isfinite(y).mean(0))
    candidates={'unchanged':base}
    for reg in (.05,.25,1,4,16):
        weights=linalg.solve(k+reg*np.eye(len(k)),kq.T,assume_a='pos').T
        candidates['correct_'+str(reg)]=base+weights@residual
        candidates['local_'+str(reg)]=mean+weights@content
    return candidates


def study(folder):
    root=folder/'external'
    a=np.load(root/'inputs.npz'); stamp=np.load(root/'held.npz'); actual=stamp['y']
    bank=np.load(root/'forecasts.npz')
    out={}
    for panel in ('NCI60','CRC65'):
        within=a['panel']==panel;cal=within&a['cal']; held=within&~a['cal']
        use=np.isfinite(actual[cal]).sum(0)>=4
        yy=actual[cal][:,use]; truth=actual[held][:,use]
        forecasts={};valid_scores={}
        for name in CANDIDATES:
            pred=bank[name][:,use].astype(float)
            hist=pred[cal];query=pred[held]
            x=a['xt'][cal];q=a['xt'][held];t=a['tt'][cal];qt=a['tt'][held]
            scores={}
            for i in range(len(x)):
                left=np.arange(len(x))!=i
                estimators=adjusted(x[left],x[i:i+1],hist[left],hist[i:i+1],yy[left],t[left],t[i:i+1])
                sd=np.maximum(np.nanstd(yy[left],axis=0),.1)
                for k,v in estimators.items():
                    scores.setdefault(k,[]).append(np.nanmean(abs(v-yy[i])/sd))
            mse={k:float(np.mean(v)) for k,v in scores.items()}
            corrected=min((k for k in mse if not k.startswith('local_')),key=mse.get)
            local=min((k for k in mse if k.startswith('local_')),key=mse.get)
            all_fit=adjusted(x,q,hist,query,yy,t,qt)
            forecasts['corrected_'+name]=all_fit[corrected];valid_scores['corrected_'+name]=[corrected,mse[corrected]]
            forecasts['localonly_'+name]=all_fit[local];valid_scores['localonly_'+name]=[local,mse[local]]
        selected=min(valid_scores,key=lambda k:valid_scores[k][1])
        forecasts['calibration_selected']=forecasts[selected]
        ext=np.load(root/(panel+'_calibrated.npz'))
        assert np.array_equal(ext['targets'],a['target'][use]) and np.allclose(ext['truth'],truth,equal_nan=True)
        for k in ext.files:
            if k not in ('original','targets','truth','scale'): forecasts[k]=ext[k]
        methods=list(forecasts)
        loss=np.stack([np.nanmean(abs(f-truth)/ext['scale'],axis=1) for f in forecasts.values()])
        av=loss.mean(1);idx=methods.index('corrected_transfer_stack')
        other=[i for i in range(len(methods)) if i!=idx and not np.array_equal(loss[i],loss[idx])]
        strongest=min(other,key=lambda i:av[i]);cmp={}
        for alt in ('transfer_stack','previous_specialist','local_median',methods[strongest]):
            ci=methods.index(alt)
            cmp[alt]=dict(gain=float(av[ci]-av[idx]),interval95=bootstrap(loss,a['donor'][held],idx,[ci]))
        out[panel]=dict(n_held=int(held.sum()),calibration=int(cal.sum()),settings=valid_scores,
                 calibration_selected=selected,strongest_distinct=methods[strongest],
                 mae={k:float(v) for k,v in zip(methods,av)},comparisons=cmp,
                 against_distinct_reselected=bootstrap(loss,a['donor'][held],idx,other))
        np.savez_compressed(root/(panel+'_corrections.npz'),**{k:v for k,v in forecasts.items()
                            if k.startswith(('localonly_','corrected_','calibration_selected'))})
    (root/'correction_scores.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print([(k,v['settings']['corrected_transfer_stack'],v['mae']['corrected_transfer_stack']) for k,v in out.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    study(p.parse_args().folder)
