"""Reassemble clean historic OOF sources and the three already evaluated recipient rosters."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_rare_head import old_control_data
from pancrispr_symmetric import P,S,A,model_variants

STUDY='2026-12-05-pancrispr-library-shrink'
RESERVE='2026-12-05-pancrispr-reserve'
NAMES=('source_project','source_ridge100','source_pc8','source_median','modern_RF',
       'authored_native','authored_affine40','authored_native_units_native','authored_native_units_affine40')
CORRESPONDING=('project','ridge_100','pc8','median','refit_published_RF',
       'goloco_authored_native','goloco_authored_affine40','goloco_authored_native_units_native','goloco_authored_native_units_affine40')


def prepare(root):
    a=root/'analyses';primary=a/P;symmetric=a/A;out=a/STUDY;out.mkdir(exist_ok=True)
    if (out/'data_receipt.json').exists():
        raise FileExistsError('Inputs already assembled')
    roster=pd.read_csv(primary/'paired_controls_roster.csv')
    with np.load(symmetric/'control_data.npz') as b,np.load(primary/'history.npz') as h,np.load(symmetric/'project_control_components.npz') as c:
        genes=b['genes'];ids=b['ids'];keep=b['keep'];patients=h['patients'];pilot=h['pilot'];bins=b['bins']
        np.testing.assert_array_equal(ids,roster.ScreenID)
        x=h['train_pilot'];y=h['train_y'][:,axis_map(h['targets'],genes)]
        original=c['forecasts'];control={n:original[list(c['names']).index(n)] for n in NAMES[:4]}
    for label,cr,ct,qr,qt in model_variants(symmetric,primary,root,genes,keep):
        control[label]=cr
    cvalues=old_control_data(root,roster,pilot,genes)
    cold=np.column_stack([x,y])[axis_map(patients,roster.PatientID)]
    cq=[]
    allids=[];alllibs=[];allpatients=[];alltissue=[];allqueries=[];group=[]
    for meta,folder,bank_file in [('first',primary,symmetric/'portable_verification_complete.npz'),('second',a/S,symmetric/'portable_verification_complete.npz'),
                                  ('reserve',a/RESERVE,a/RESERVE/'reserve_forecasts.npz')]:
        table=pd.read_csv(folder/'roster.csv').set_index('ScreenID')
        with np.load(folder/'inputs.npz') as q,np.load(bank_file) as b:
            subset=q['primary'] if 'primary' in q else np.ones(len(q['ids']),dtype=bool)
            query_ids=q['ids'][subset]
            input_values=q['fitness'] if 'fitness' in q else np.where(q['measured_pilot'],q['test_pilot'],np.nan)
            allqueries.extend(input_values[subset]);allids.extend(query_ids);alllibs.extend(table.loc[query_ids].Library)
            allpatients.extend(table.loc[query_ids].PatientID);alltissue.extend(table.loc[query_ids].OncotreeLineage);group.extend([meta]*len(query_ids))
            bank=b['forecasts'];rows=axis_map(b['ids'],query_ids);cols=axis_map(b['genes'],genes);methods=list(b['methods'])
            cq.append(np.stack([bank[methods.index(k)][np.ix_(rows,cols)] for k in CORRESPONDING]))
    d=out/'development.npz';cs=out/'control_sources.npz';qs=out/'query_sources.npz'
    np.savez_compressed(d,genes=genes,pilot=pilot,patients=patients,x=x,y=y,cids=ids,cpatients=roster.PatientID.to_numpy(str),
                        clibs=roster.Library.to_numpy(str),cvalues=cvalues,cold=cold,noncontrol=keep,bins=bins,qids=allids,qpatients=allpatients,
                        qlibs=alllibs,qtissues=alltissue,qraw=np.array(allqueries),cohort=group)
    np.savez_compressed(cs,genes=genes,ids=ids,names=NAMES,raw=np.stack([control[k] for k in NAMES]))
    np.savez_compressed(qs,genes=genes,ids=allids,names=NAMES,raw=np.concatenate(cq,axis=1))
    (out/'data_receipt.json').write_text(json.dumps({f.name:digest(f) for f in (d,cs,qs)},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    prepare(parser.parse_args().root)
