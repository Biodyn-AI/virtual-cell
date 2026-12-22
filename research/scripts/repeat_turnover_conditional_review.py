"""Issue new calibration-only mixtures and assess them on the closed multilateral retention study."""
import io
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import normalize_source
from repeat_turnover_multichemistry_score import COMPONENTS, NOMINEE, physical_target, verify_release
from repeat_turnover_sparse_source import save_json, save_npz


def prepare(root, stage, site):
    local = root/(site+'_local.npz')
    with np.load(local) as b:
        native = normalize_source(b)
    train = native['anchor'] & np.isfinite(native['late'])
    query = ~native['anchor']
    ids, anchors = native['gene'][query], native['gene'][train]
    components, held, sources = [], [], {local.name: digest(local)}
    for member in COMPONENTS:
        method, column = member.split('/', 1)
        source = root/'models'/(site+'_'+method+'.npz')
        with np.load(source) as b:
            np.testing.assert_equal(b['ids'], ids)
            np.testing.assert_equal(b['train_ids'], anchors)
            components.append(b['oof'])
            held.append(b['values'][:, b['names'].tolist().index(column)])
        sources[source.name] = digest(source)
    source = stage/(site+'_packet.npz')
    save_npz(source, dict(ids=ids, train_ids=anchors, early_cal=native['early'][train], early_query=native['early'][query],
                          cal_target=native['late'][train], oof=np.column_stack(components), prediction=np.column_stack(held)))
    save_json(source.with_suffix('.json'), dict(packet=digest(source), source=sources, held_outcomes_read=0))
    return source


def run(root, stage, adapter):
    stage.mkdir(exist_ok=True, parents=True)
    verify_release(root)
    core = Path(__file__).with_name('repeat_turnover_conditional_weights.py')
    sites = ['colorado', 'padova', 'colorado_diff']
    for site in sites:
        packet = prepare(root, stage, site)
        issued = stage/(site+'_forecast.npz')
        if not issued.with_suffix('.json').is_file():
            raw = remote(adapter, core.read_text(), packet.read_bytes())
            with np.load(io.BytesIO(raw)) as bank, np.load(packet) as b:
                names, values = bank['names'].tolist(), bank['values']
                if values.shape != (len(b['ids']), 8) or len(set(names)) != 8 or not np.isfinite(values).all():
                    raise ValueError('Incomplete conditional or empirical receiving predictions')
                with np.load(root/'models'/(site+'_issued.npz')) as original:
                    np.testing.assert_equal(b['ids'], original['ids'])
                    registered = original['values'][:, original['names'].tolist().index(NOMINEE)]
                    np.testing.assert_allclose(values[:, names.index('global_three')], registered, atol=2e-15, rtol=0)
                save_npz(issued, dict(ids=b['ids'], **{key: bank[key] for key in bank}))
            save_json(issued.with_suffix('.json'), dict(packet=digest(packet), source=digest(core), issued=digest(issued),
                                                       outputs=names, held_outcomes_read=0))
    historical = json.loads((root/'scores.json').read_text())
    reports = {}
    for site in sites:
        issued = stage/(site+'_forecast.npz'); physical = root/(site+'_truth.npz')
        witness = json.loads(issued.with_suffix('.json').read_text())
        if (witness['packet'] != digest(stage/(site+'_packet.npz')) or witness['source'] != digest(core)
                or witness['issued'] != digest(issued) or historical['sites'][site]['truth_sha256'] != digest(physical)):
            raise ValueError('A bound numerical source changed')
        with (np.load(physical) as outcome, np.load(issued) as bank,
              np.load(root/'models'/(site+'_issued.npz')) as original):
            lookup = dict(zip(outcome['ids'], range(len(outcome['ids'])), strict=True))
            observed = outcome['late'][[lookup[g] for g in bank['ids']]]
            target = physical_target(observed, np.arange(observed.shape[1]))
            valid = np.isfinite(target)
            names = original['names'].tolist()
            mae = np.abs(original['values'][valid] - target[valid, None]).mean(0)
            reported = historical['sites'][site]['assays']['all']['method_mae']
            if isinstance(reported, dict):
                baseline = [reported[name] for name in names]
            else:
                np.testing.assert_equal(names, historical['sites'][site]['method_order'])
                baseline = reported
            np.testing.assert_allclose(mae, baseline, atol=1e-12, rtol=0)
            new_names = bank['names'].tolist(); new_mae = np.abs(bank['values'][valid] - target[valid, None]).mean(0)
            who = new_names.index('conditional_kinetic')
            # global_three duplicates the registered nominee and remains visible as a numerical control.
            all_mae = dict(zip(names + new_names, np.r_[mae, new_mae].tolist(), strict=True))
            best = min((m for m in all_mae if m!='conditional_kinetic'), key=all_mae.__getitem__)
            reports[site] = dict(issued=len(target), observed=int(valid.sum()), all_mae=all_mae,
                                 rank=1+int((np.r_[mae, new_mae] < new_mae[who]-1e-12).sum()), strongest=best,
                                 margin=all_mae[best]-new_mae[who],
                                 kinetic_gain=all_mae['matched_public_only']-new_mae[who],
                                 gain_vs_original=all_mae['global_three']-new_mae[who],
                                 median_component_weights=np.median(bank['weights'],axis=0).tolist(),
                                 positive_kinetic_weight_fraction=float((bank['weights'][:,0]>0).mean()))
    save_json(stage/'development.json', dict(model=digest(core), original_release=digest(root/'release.json'),
                                            previous_score=digest(root/'scores.json'), sites=reports))


if __name__ == '__main__':
    run(*(Path(s) for s in sys.argv[1:4]))
