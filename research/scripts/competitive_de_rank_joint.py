"""Seal a single nonnegative expression profile that combines DE and perturbation-identity evidence."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_crispri import dump,load
from competitive_luan import index

RULES=('kernel','centered','mix25','mix50','signed25','signed50','clip','clip25')


def physical(control,centered,kernel):
    """Combine two absolute mean forecasts, applying log-ratio rules only to expressed controls."""
    control=np.asarray(control,dtype=float)
    centered=np.asarray(centered,dtype=float);kernel=np.asarray(kernel,dtype=float)
    if centered.shape!=kernel.shape or centered.shape[-1]!=len(control) or min(control.min(),centered.min(),kernel.min())<0:
        raise ValueError('Expected aligned nonnegative expression means')
    # The finite floor is only used inside logarithms. An exactly zero predicted mean has
    # infinite absolute log-fold, so any finite cap should be reached in its original direction.
    baseline=np.expm1(control)
    def ratio(mean):
        numerator=np.maximum(np.expm1(mean),np.finfo(float).tiny)
        return np.log2(numerator/np.where(baseline>0,baseline,1.))
    identity=ratio(centered);de=ratio(kernel)
    sign=np.where(centered!=control,np.sign(identity),np.sign(de))
    envelope=np.abs(de)
    def restore(logfold):
        response=np.log1p(baseline*np.exp2(np.clip(logfold,-1000.,1000.)))
        return np.where(baseline>0,response,centered)
    signed=restore(sign*envelope)
    values={'kernel':kernel,'centered':centered}
    for weight in (.25,.5):
        suffix=str(int(weight*100))
        values['mix'+suffix]=weight*kernel+(1-weight)*centered
    for weight in (.25,.5):
        values['signed'+str(int(weight*100))]=(1-weight)*signed+weight*centered
    for name,fraction in [('clip',0.),('clip25',.25)]:
        values[name]=restore(sign*np.minimum(envelope,np.abs(identity)+fraction*envelope))
    return {k:v.astype(np.float32) for k,v in values.items()}


def freeze(kernelfile,kernelreceipt,selection,centerfile,out,receipt):
    selected=load(selection);prior=load(kernelreceipt)
    if selected['freeze_sha256']!=sha256(kernelreceipt.read_bytes()).hexdigest():raise ValueError('Kernel selection identity changed')
    with np.load(kernelfile) as de,np.load(centerfile) as centers:
        genes=de['genes'].tolist();cols=index(centers['genes'],genes);ctrl=centers['control'][cols]
        if np.max(np.abs(de['control']-ctrl))>1.e-4:raise ValueError('The two training references differ')
        bank=dict(control=ctrl,genes=np.array(genes))
        for split in ('validation','test'):
            names=de[split+'_targets'].tolist();rows=index(centers[split+'_targets'],names)
            k=split+'_mean_'+selected['physical'];forecast=de[k]
            if sha256(forecast.tobytes()).hexdigest()!=prior['arrays'][k]:raise ValueError('Invalid DE kernel bank')
            ver=centers[split+'_centered'][np.ix_(rows,cols)]
            means=physical(ctrl,ver,forecast)
            bank[split+'_targets']=np.array(names)
            for name,v in means.items():bank[split+'_mean_'+name]=v
    np.savez_compressed(out,**bank)
    dump(receipt,dict(methods=list(RULES),selection_endpoint='historical_anchor_score',
                      plan_sha256=sha256((Path(__file__).resolve().parents[1]/'docs/competitive_de_rank_joint_plan.md').read_bytes()).hexdigest(),
                      kernel_selection_sha256=sha256(selection.read_bytes()).hexdigest(),
                      centered_source_sha256=sha256(centerfile.read_bytes()).hexdigest(),
                      arrays={k:sha256(v.tobytes()).hexdigest() for k,v in bank.items()}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('kernel','kernel_receipt','selection','centered','output','receipt'):cli.add_argument(k,type=Path)
    a=cli.parse_args();freeze(a.kernel,a.kernel_receipt,a.selection,a.centered,a.output,a.receipt)
