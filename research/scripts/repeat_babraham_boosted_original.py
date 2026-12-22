"""Reproduce the original 18 boosted-tree forecasts before issuing the Babraham readouts."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import repeat_dry_mass_models as algorithms
import repeat_turnover_multichemistry_fit as issuer
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def issue(study,stage,site):
    history=study.parent/'2026-12-07-repeat-turnover-multichemistry'
    source=history/'repro/issuing_code'
    for path in (Path(issuer.__file__),Path(algorithms.__file__)):
        if digest(path)!=digest(source/path.name):raise ValueError('Different historical boosted regression')
    historical=site=='padova'
    if site not in ('padova','author_group_ms2','author_group_ms1'):raise ValueError(site)
    if not historical and (study/'release.json').exists():raise ValueError('Held model already released')
    where=history if historical else study
    feature=where/'models'/(site+'_features.npz')
    checkpoint=stage/'padova_boosted_parity.json'
    versions={k:importlib.metadata.version(k) for k in ('xgboost','catboost','lightgbm','numpy','scikit-learn')}
    inputs=json.loads((stage/'source_packets.json').read_text())
    if not historical:
        check=json.loads(checkpoint.read_text())
        if check['versions']!=versions or inputs['panels'][site]['features']!=digest(feature):
            raise ValueError('Different runtime or masked Babraham panel')
    with np.load(feature) as b:
        ids=b['ids'][b['test']];train=b['ids'][b['train']]
        if np.isfinite(b['y'][b['test']]).any():raise ValueError('The scoring targets are visible')
    with tempfile.TemporaryDirectory(dir=stage) as scratch:
        tmp=Path(scratch);(tmp/'models').mkdir()
        os.link(feature,tmp/'models'/feature.name)
        issuer.issue(tmp,site,'boosted',None)
        issued=tmp/'models'/(site+'_boosted.npz')
        with np.load(issued) as b:
            np.testing.assert_equal(b['ids'],ids);np.testing.assert_equal(b['train_ids'],train)
            if b['values'].shape!=(len(ids),18) or not np.isfinite(b['values']).all():raise ValueError('Incomplete original boosted field')
            metrics=dict(versions=versions,training=len(train),queries=len(ids),methods=18,features=digest(feature),
                         original=digest(source/Path(issuer.__file__).name),implementation=digest(source/Path(algorithms.__file__).name),
                         held_outcomes_in_fit=0,forecast=digest(issued))
            if historical:
                previous=history/'models/padova_boosted.npz'
                with np.load(previous) as ref:
                    for column in ('ids','train_ids','names'):np.testing.assert_equal(ref[column],b[column])
                    error=np.abs(ref['values']-b['values'])
                    np.testing.assert_allclose(b['values'],ref['values'],rtol=0.,atol=2e-6)
                    metrics.update(previous=digest(previous),max_error=error.max(0).tolist(),values=int(error.size))
                save_json(checkpoint,metrics)
            else:
                destination=study/'models'/issued.name
                if destination.exists() and digest(destination)!=digest(issued):raise ValueError('An existing Babraham forecast differs')
                if not destination.exists():os.link(issued,destination)
                save_json(stage/(site+'_boosted.json'),dict(metrics,historical_parity=digest(checkpoint)))


if __name__=='__main__':
    issue(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
