"""Recover the seven published historical projections and compare their stack in completed studies."""
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import historical, normalize_source
from repeat_turnover_multichemistry_fit import calibration_folds
from repeat_turnover_multichemistry_score import physical_target, verify_release
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_timed import features, fit_transport


def prepare(root, earlier, stage, site, archive):
    local = root/(site+'_local.npz')
    with np.load(local) as b:
        native = normalize_source(b)
    x, projection = features(native, archive)
    train = native['anchor'] & np.isfinite(native['late']); held = ~native['anchor']
    fold = calibration_folds(native['gene'])
    src = root/'models'/(site+'_classical.npz')
    with np.load(src) as baseline, np.load(earlier/(site+'_packet.npz')) as prior:
        names = baseline['names'].tolist()
        source_names = ['source_'+str(j+1)+'/calibrated' for j in range(projection.shape[1])]
        reference = baseline['values'][:, [names.index('native/'+n) for n in source_names]]
        np.testing.assert_equal(prior['ids'], native['gene'][held]); np.testing.assert_equal(prior['train_ids'], native['gene'][train])
        path = stage/(site+'_packet.npz')
        save_npz(path, dict(x=x, projection=projection, train=train, held=held, target=native['late'], folds=fold,
                            oof=prior['oof'], prediction=prior['prediction'], ids=prior['ids'], train_ids=prior['train_ids'],
                            source_names=np.array(source_names), source_reference=reference))
    save_json(path.with_suffix('.json'), dict(packet=digest(path), local=digest(local), individual_sources=digest(src),
                                              original_calibration=digest(earlier/(site+'_packet.npz')), held_outcomes_read=0))
    return path


def run(root, earlier, stage, adapter):
    stage.mkdir(exist_ok=True, parents=True); verify_release(root)
    source = Path(__file__).with_name('repeat_turnover_source_stack.py')
    # Carry the actual registered source-fitter function to Linux as an in-memory module.
    definition = 'import warnings\nimport numpy as np\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import Ridge\n' + inspect.getsource(fit_transport)
    program = ("import sys, types\nm=types.ModuleType('repeat_turnover_timed')\nsys.modules[m.__name__]=m\nexec("
               + repr(definition) + ",m.__dict__)\n" + source.read_text())
    archive = historical(root)
    sites = ('colorado', 'padova', 'colorado_diff')
    for site in sites:
        packet = prepare(root, earlier, stage, site, archive)
        issued = stage/(site+'_forecast.npz')
        if not issued.with_suffix('.json').is_file():
            returned = remote(adapter, program, packet.read_bytes())
            with np.load(io.BytesIO(returned)) as b, np.load(packet) as p:
                np.testing.assert_equal(b['ids'], p['ids'])
                if b['values'].shape!=(len(p['ids']),9) or not np.isfinite(b['values']).all():
                    raise ValueError('Incomplete original-source comparison')
            issued.write_bytes(returned)
            save_json(issued.with_suffix('.json'),dict(packet=digest(packet), source=digest(source), original_fit=digest(Path(inspect.getfile(fit_transport))),
                                                       output=digest(issued), held_outcomes_read=0))
    original = json.loads((root/'scores.json').read_text()); result={}
    for site in sites:
        physical=root/(site+'_truth.npz'); target=stage/(site+'_forecast.npz'); receipt=json.loads(target.with_suffix('.json').read_text())
        if (receipt['packet']!=digest(stage/(site+'_packet.npz')) or receipt['source']!=digest(source)
                or receipt['output']!=digest(target) or digest(physical)!=original['sites'][site]['truth_sha256']):
            raise ValueError('Historical receiver inputs have changed')
        with np.load(physical) as b, np.load(target) as f:
            lookup=dict(zip(b['ids'],range(len(b['ids'])),strict=True)); obs=b['late'][[lookup[v] for v in f['ids']]]
            actual=physical_target(obs,np.arange(obs.shape[1])); keep=np.isfinite(actual)
            previous=json.loads((earlier/'development.json').read_text())['sites'][site]['all_mae']
            field=dict(previous); field.update(zip(f['names'],np.abs(f['values'][keep]-actual[keep,None]).mean(0).tolist(),strict=True))
            name='archive_stack'; strongest=min((k for k in field if k!=name),key=field.__getitem__)
            result[site]=dict(issued=len(actual),observed=int(keep.sum()),rank=1+sum(v<field[name]-1e-12 for v in field.values()),
                              strongest=strongest,margin=field[strongest]-field[name], mae=field,
                              weights=f['weights'][f['allocation_names'].tolist().index(name)].tolist(),
                              original_archive_prediction_maximum_error=float(f['source_check_maximum'].max()))
    save_json(stage/'development.json',dict(model=digest(source), registrations=digest(root/'release.json'),
                                            source_order='early distribution distance, then laboratory identifier',sites=result))


if __name__ == '__main__':
    run(*(Path(s) for s in sys.argv[1:5]))
