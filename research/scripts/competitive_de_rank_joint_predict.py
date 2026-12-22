"""Run the selected joint H1 predictor for archived or newly named donor perturbations."""
import argparse
from pathlib import Path

import numpy as np

from competitive_arc_reference_predict import predict as donor_predict
from competitive_crispri import dump,load
from competitive_de_rank_joint import physical
from competitive_de_rank_predict import forecast
from competitive_luan import index
from competitive_pluripotent_inputs import nour


def predict(package,targets,requested,out,donors=None):
    raw=package/'raw';fixed=package/'derived'
    selection=load(package/'workspace/results/competitive_de_rank_joint_selected.json.gz')
    choice=selection['physical']
    de=forecast(fixed/'inference.npz',raw,targets,None)
    genes=de['genes'];selected=genes if requested is None else requested
    missing=sorted(set(selected)-set(genes))
    if missing:raise ValueError('Unavailable H1 readouts: '+', '.join(missing))
    columns=index(genes,selected)
    with np.load(fixed/'centered-means.npz') as centers,np.load(fixed/'tail_model.npz') as model:
        cols=index(centers['genes'],genes);control=centers['control'][cols]
        where={name:(s,i) for s in ('validation','test') for i,name in enumerate(centers[s+'_targets'].tolist())}
        identities={};sources={}
        # Preserve full-source coverage for the registered validation/test perturbations.
        if donors is None:
            for name in targets:
                if name in where:
                    split,i=where[name];identities[name]=centers[split+'_centered'][i,cols];sources[name]='archived_six_donor'
        new=[t for t in targets if t not in identities]
        if new:
            original_genes=model['genes'].tolist();positions=index(original_genes,genes)
            profiles={'nour':nour(raw,new,original_genes)}
            if donors is not None:
                with np.load(donors,allow_pickle=False) as extra:
                    ix=np.ix_(index(extra['targets'],new),index(extra['genes'],original_genes))
                    profiles.update({k:extra[k][ix] for k in model['sources'].tolist() if k in extra})
            x=donor_predict(model,profiles,new)['nonnegative_mean'][:,positions]
            for t,row in zip(new,x):
                identities[t]=row;sources[t]='supplied_donors' if donors is not None else 'KOLF_only'
    responses={}
    for t in targets:
        x=de['targets'][t]
        kernel=np.asarray(x['mean_single_cell_log'])[None,:]
        response=physical(control,identities[t][None,:],kernel)[choice][0,columns]
        responses[t]=dict(source=sources[t],training_identity=x['training_identity_held_out'],
                          mean_single_cell_log=response.tolist(),mean_difference=(response-control[columns]).tolist())
    dump(out,dict(selected=choice,genes=selected,targets=responses,unit=de['mean_scale']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('package',type=Path);cli.add_argument('output',type=Path)
    cli.add_argument('--target',action='append',required=True);cli.add_argument('--gene',action='append')
    cli.add_argument('--donors',type=Path,help='Optional NPZ with named target and gene axes and compatible donor profiles')
    a=cli.parse_args();predict(a.package,a.target,a.gene,a.output,a.donors)
