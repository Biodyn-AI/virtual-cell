"""Calibrate organoid gene-effect forecasts using four new local screens and basal RNA."""
import argparse
from pathlib import Path
import numpy as np

from organoid_assay_bridge import ridge
from organoid_fewshot_v3 import shrink_offset
from organoid_fewshot_v3_refine import group_fit
from organoid_trplet_score import axis_map
from predict_organoid_nomination_v2 import read_query


def validate_donors(training,receiving):
    if len(training)!=4 or len(set(training))!=4:raise ValueError('Provide exactly four distinct calibration donor IDs')
    if not len(receiving) or len(set(receiving))!=len(receiving) or set(training)&set(receiving):raise ValueError('Receiving donor IDs must be unique and separate from calibration')


def run(reference,calibration,query,destination):
    with np.load(reference) as fit,np.load(calibration) as c,np.load(query) as q:
        genes=fit['genes'];required=fit['rna'];ci,x=read_query(dict(genes=c['rna'],tpm=c['tpm'],ids=c['ids']),required)
        qi,z=read_query(dict(genes=q['rna'],tpm=q['tpm'],ids=q['ids']),required);validate_donors(ci,qi)
        y=c['fitness'][:,axis_map(c['genes'],genes)]
        if y.shape!=(4,len(genes)) or not np.isfinite(y).all():raise ValueError('Require all four gene-effect profiles on the released target panel')
        incoming=np.vstack((x,z));op=ridge(fit['org_x'],fit['org_y'],incoming)
        projected=fit['target']+fit['slope']*(op-fit['source'])
        conventional=ridge(fit['cell_x'],fit['cell_y'],incoming[:,fit['cell_rna']]);base=.5*(projected+conventional)
        offset=shrink_offset(y-base[:4],fit['features'],genes)
        alpha,w,static,ctr=group_fit(y,base[:4],fit['local_anchor'],fit['features'],genes)
        np.savez_compressed(destination,genes=genes,ids=qi,individual=base[4:]+offset,static=np.broadcast_to(base[:4].mean(0)+offset,op[4:].shape),
                            refined=static+w*(base[4:]-ctr),refined_static=np.broadcast_to(static,op[4:].shape),calibration_ids=ci,
                            selected_empirical_weight=alpha,selected_rna_weight=w)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('reference','calibration','query','destination'):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
