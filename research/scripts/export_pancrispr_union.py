"""Export the post-unblinding all-source forecast head without distributing the publisher's weights."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np

from pancrispr_landmark_score import output_fit
from pancrispr_independent_refit import hash_file
from pancrispr_symmetric import data_paths
from organoid_trplet_score import axis_map


def build(root):
    p,a,v=data_paths(root);out=a/'portable-union';out.mkdir(exist_ok=True)
    seal=json.loads((a/'forecast_seal.json').read_text());weights=seal['weights']['unrestricted'];recipes=dict(seal['weights'])
    extra=a/'source_ablation_seal.json'
    if extra.exists():recipes.update({n:v for n,v in json.loads(extra.read_text())['weights'].items() if n.startswith('without_')})
    with np.load(p/'project_all.npz') as z,np.load(p/'history.npz') as h,np.load(a/'control_data.npz') as d,np.load(p/'native_pilot.npz') as n:
        genes=z['genes'];keep=d['keep'];hist=h['train_y'][:,axis_map(h['targets'],genes)]
        setting={k:n[k] for k in ('target','source','slope')};setting.update(genes=genes,components=weights['components'],weights=weights['weights'],pooled=weights['pooled'],recipes=json.dumps(recipes))
    # The original 1,009-patient affine shrinkage pooled information across
    # exactly the frozen shared coverage. Preserve that original calibration.
    with np.load(p/'global_forecasts.npz') as historical_bank:shared=axis_map(genes,historical_bank['genes'])
    for name in ('authored','authored_native_units'):
        with np.load(p/(name+'.npz')) as z:
            trained=z['predictions'][:len(hist),axis_map(z['genes'],genes)]
            fit=output_fit(trained[keep],hist[keep])
            for k in ('center_x','center_y','slope'):setting[name+'_'+k]=fit[k]
            full=output_fit(trained,hist);registered=output_fit(trained[:,shared],hist[:,shared])
            for k,value in full.items():
                value[shared]=registered[k];setting[name+'_full_'+k]=value
    np.savez_compressed(out/'union.npz',**setting)
    for path in [p/'portable/parameters.npz',p/'portable-library/calibration.npz',v/'refit_author_query.npz']:shutil.copyfile(path,out/path.name)
    scripts=Path(__file__).parent
    for name in ('pancrispr_forest_reader.py','pancrispr_independent_refit.py','predict_pancrispr_landmark.py','predict_pancrispr_library.py','predict_pancrispr_union.py'):shutil.copyfile(scripts/name,out/name)
    shutil.copyfile(scripts.parent/'docs/predict_pancrispr_union.md',out/'README.md')
    shutil.copyfile(p/'portable-library/example_query.npz',out/'example_query.npz')
    manifest=dict(source_ablation_sha256=hash_file(extra) if extra.exists() else None,forecast_seal_sha256=hash_file(a/'forecast_seal.json'),authors_reference='https://doi.org/10.5281/zenodo.14251390',authors_md5='3811e49729e22d3146d2d57c04f0834c',files={name:hash_file(out/name) for name in ('parameters.npz','calibration.npz','union.npz','refit_author_query.npz')})
    (out/'parameters.json').write_text(json.dumps(manifest,indent=2)+'\n');print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);build(p.parse_args().root)
