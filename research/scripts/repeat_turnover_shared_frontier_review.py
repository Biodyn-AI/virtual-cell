"""Compare single-lab weight transfer and joint feasibility on three disclosed protein experiments."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import COMPONENTS, physical_target, verify_release
from repeat_turnover_sparse_source import save_json, save_npz


GROUPS = ('three_components', 'ten_components', 'original_266')


def review(root, archive, bounds, stage, adapter):
    verify_release(root)
    declared = json.loads((root/'scores.json').read_text())
    earlier = json.loads((archive/'development.json').read_text())['sites']
    physical = {}
    source_files = {}
    designs = {}
    samples = {}
    for site in ('colorado', 'padova', 'colorado_diff'):
        bank = root/'models'/(site+'_issued.npz')
        truth = root/(site+'_truth.npz')
        if digest(truth) != declared['sites'][site]['truth_sha256']:
            raise ValueError('Historical receiver outcome changed')
        with np.load(bank) as b, np.load(truth) as t:
            ids = b['ids']
            names = b['names'].tolist()
            values = b['values']
            idx = dict(zip(t['ids'], range(len(t['ids'])), strict=True))
            late = t['late'][[idx[g] for g in ids]]
            target = physical_target(late, np.arange(late.shape[1]))
        source_files[site] = dict(issued=digest(bank), target=digest(truth))
        physical[site] = target
        samples[site] = ids
        component_names = list(COMPONENTS)
        source_names = ['classical/native/source_'+str(i)+'/calibrated' for i in range(1,8)]
        designs[site] = {}
        for label, field in zip(GROUPS, (component_names, component_names+source_names, sorted(names)), strict=True):
            designs[site][label] = (field, values[:, [names.index(c) for c in field]])

    sites = ('colorado', 'padova')
    benchmarks = [min(earlier[site]['mae'].values()) for site in sites]
    stage.mkdir(exist_ok=True, parents=True)
    solver = Path(__file__).with_name('repeat_turnover_shared_frontier.py')
    # The transfer calculation only reads weights trained in the designated donor
    # laboratory; the third experiment receives Padova's weights as a separate check.
    transfers = {}
    for site, donor in [('colorado','padova'), ('padova','colorado'), ('colorado_diff','padova')]:
        calibrated = {}
        witnesses = {}
        for label in GROUPS:
            names, values = designs[site][label]
            source = bounds/(donor+'_'+label+'.json')
            witness = json.loads(source.read_text())
            if witness['physical'] != source_files[donor]['target'] or witness['original'] != source_files[donor]['issued']:
                raise ValueError('External donor fit is unbound to its physical outcomes or original bank')
            weights = np.array([witness['bound']['weights'].get(name, 0.) for name in names])
            np.testing.assert_allclose(weights.sum(), 1., atol=1e-8, rtol=0.)
            calibrated['other_lab_'+label] = values @ weights
            witnesses[label] = digest(source)
        stored = stage/(site+'_forecast.npz')
        save_npz(stored, dict(ids=samples[site], names=np.array(list(calibrated)), values=np.column_stack(list(calibrated.values()))))
        selected = np.isfinite(physical[site])
        losses = {k:float(np.abs(v[selected]-physical[site][selected]).mean()) for k,v in calibrated.items()}
        rivals = dict(earlier[site]['mae']); rivals.update(losses)
        transfers[site] = dict(donor=donor, observed=int(selected.sum()), mae=losses,
                               ranks={k:1+sum(v < error-1e-12 for v in rivals.values()) for k, error in losses.items()},
                               strongest=min(rivals, key=rivals.get), field_size=len(rivals))
        save_json(stored.with_suffix('.json'), dict(donor=donor, donor_fits=witnesses, inputs=source_files,
                                                   output=digest(stored), receiver_weight_calibration_outcomes=0))
    joint = {}
    for label in GROUPS:
        destination = stage/(label+'_joint.json')
        if destination.exists():
            saved = json.loads(destination.read_text())
            if saved['sources'] != source_files or saved['solver'] != digest(solver):
                raise ValueError('The existing bound used different source material')
        else:
            request={}
            for i, site in enumerate(sites):
                names, values = designs[site][label]
                if names != designs[sites[0]][label][0]:
                    raise ValueError('The predictor ordering differs between sites')
                keep = np.isfinite(physical[site])
                request['x'+str(i)] = values[keep]
                request['y'+str(i)] = physical[site][keep]
            packet = io.BytesIO()
            np.savez_compressed(packet, **request, names=names, benchmarks=benchmarks)
            saved = dict(sources=source_files, solver=digest(solver), benchmark_source=digest(archive/'development.json'),
                         bound=json.loads(remote(adapter, solver.read_text(), packet.getvalue())))
            save_json(destination, saved)
        joint[label] = saved['bound']
    save_json(stage/'comparison.json', dict(sites=sites, benchmark=benchmarks, transfer=transfers, joint=joint,
                                          implementation=digest(Path(__file__)), exploratory=True))


if __name__ == '__main__':
    review(*(Path(p) for p in sys.argv[1:6]))
