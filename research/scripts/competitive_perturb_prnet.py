"""Run the published PRnet LINCS model and its released weights on external MCF7 vehicles."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from lineage_clock import save

CHECKPOINT='lincs_best_epoch_all.pt'
DOSES=(.04,.075,.5,1.)
OFFICIAL_SHA256={
    'models/PRnet.py':'024f39a07e2887fea45a42f60b07b3ba17dc7501f134285ff72798eacb8bea3e',
    'data/_utils.py':'b72ad61f7e4e1389a62ce50db144627e1d5d5f16fccee4c17f05ab29328d4b5e',
    'data/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'models/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'checkpoint/lincs_best_epoch_all.pt':'f4b69f6fbcbfab3636b1e0a9eb64c32ccf61ea48431f05ba8433e3678713e8c8',
}


def normalize(rows,target):
    return np.log1p(rows/(rows.sum(axis=1,keepdims=True)/target))


def inference(folder, source):
    import torch
    for name,expected in OFFICIAL_SHA256.items():
        if sha256((folder/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Official PRnet artifact changed: {name}')
    sys.path.insert(0,str(folder.resolve()))
    from models.PRnet import PGM
    from data._utils import Drug_dose_encoder
    torch.set_num_threads(1)
    torch.manual_seed(4711)
    weights=folder/'checkpoint'/CHECKPOINT
    net=PGM(x_dim=978,c_dim=64,n_dim=10,hidden_layer_sizes=[128],z_dimension=64,
            adaptor_layer_sizes=[128],comb_adapt_dim=1024,dr_rate=.05)
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.eval()
    target=source['size_target']
    control=torch.tensor(normalize(source['vehicles'],target),dtype=torch.float32)
    smiles=str(source['condition_smiles'])
    # Integrate the latent normal while retaining a separate Gaussian observation-sampling sensitivity.
    batch=control.repeat((64,1))
    # The deposited Level-3 values are already log-expression intensities. Invert the
    # authors' extra normalize_total/log1p preprocessing on each well's vehicle scale.
    vehicle_scale=torch.as_tensor(source['vehicles'].sum(axis=1)/target).repeat(64)[:,None]
    noise=torch.randn(len(batch),10)
    noise_obs=torch.randn_like(batch)
    pred={}; sampled={}
    for dose in (0.,*DOSES):
        code=Drug_dose_encoder([smiles],[dose])[0]
        label=torch.tensor(code,dtype=torch.float32).expand(len(batch),-1)
        with torch.inference_mode():
            output=net(batch,label,noise)
            mean,variance=output.chunk(2,dim=1)
            mean=mean.clamp(1e-3,1e3)
            sigma=torch.nn.functional.softplus(variance).sqrt().clamp(1e-3,1e3)
            pred[dose]=(mean.expm1()*vehicle_scale).mean(dim=0).numpy()
            sampled[dose]=((mean+sigma*noise_obs).expm1()*vehicle_scale).mean(dim=0).numpy()
    genes=source['genes'].tolist()
    log_control=source['vehicles'].mean(axis=0)
    # The published profiles include palbociclib. These are external empirical donors for the receiving studies.
    differences=source['drugs']-source['pairs']
    groups={}
    for dose in sorted(np.unique(source['doses'])):
        where=source['doses']==dose
        plates=source['drug_plates'][where]
        groups[float(dose)]=np.mean([differences[where][plates==plate].mean(axis=0)
                                    for plate in sorted(set(plates))],axis=0)
    grid=np.array(sorted(groups))
    predictions={}
    for dose in DOSES:
        donor=np.array([np.interp(np.log(dose),np.log(grid),[groups[d][i] for d in grid]) for i in range(len(genes))])
        predictions[str(dose)]={k:dict(zip(genes,np.asarray(v,dtype=float).tolist())) for k,v in {
            'prnet':pred[dose]-log_control,
            'prnet_zero_dose_corrected':pred[dose]-pred[0.],
            'prnet_sampled':sampled[dose]-log_control,
            'lincs_measured':donor,
        }.items()}
    return dict(prnet_commit='f19174bde3ed2633f54c7831799cc38c4ffc7a0d',
        checkpoint_sha256=sha256(weights.read_bytes()).hexdigest(),n_landmarks=len(genes),
        n_source_vehicles=int(source['n_controls']),n_vehicle_plates=int(source['n_control_plates']),
        selected_vehicles=source['vehicle_ids'].tolist(),palbociclib_rows=source['drug_ids'].tolist(),
        selected_plates=source['vehicle_plates'].tolist(),normalized_library_size=float(target),
        dose_units='uM',latent_draws_per_control=64,source_compendium_includes_MCF7_palbociclib=True,
        source_cell_types=source['cell_names'].tolist(),predictions=predictions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('official_repository',type=Path)
    parser.add_argument('subset',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with np.load(args.subset,allow_pickle=False) as frozen:
        save(args.output,inference(args.official_repository,frozen))
