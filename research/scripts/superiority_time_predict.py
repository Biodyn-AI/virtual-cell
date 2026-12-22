"""Issue CDK2 reporter forecasts from frozen reference files and an incoming cohort."""
import argparse
import json
from pathlib import Path

import numpy as np

from superiority_time_fit import forecast, read
from superiority_time_release import adapt, expected_curves
from superiority_time_replication import add_mixtures
from vhcell.landmark_transfer import LandmarkTransfer


def predict(folder, mode, pilot_path, reference_path=None):
    """Return observation identifiers and future CDK2 levels in the pilot's measurement units."""
    pretrained = LandmarkTransfer.load(folder/'cdk2_levels.npz')
    with np.load(pilot_path) as pilot:
        early = pilot['x']
        if not np.isfinite(early).all():
            raise ValueError('Forecasting requires finite pilot features')
        if mode == 'mcf7':
            if early.ndim!=2 or early.shape[1]!=9:
                raise ValueError('MCF7 requires nine ordered pilot features')
            _, groups, x, y = read(folder,'history',True)
            weights = json.loads((folder/'weights.json').read_text())
            return pilot['names'],forecast(x,y,groups,early,pretrained,weights)['state_stack']
        ids, arms, cal = (pilot[k] for k in ('ids','groups','cal'))
        if cal.dtype!=bool or len(set(ids))!=len(ids) or early.shape!=(len(ids),3):
            raise ValueError('Expect unique IDs, three readings and a Boolean reference mask')
    if reference_path is None:
        raise ValueError('Supply measured reference trajectories from the receiving conditions')
    with np.load(reference_path) as refs:
        np.testing.assert_array_equal(ids[cal],refs['ids'])
        np.testing.assert_array_equal(arms[cal],refs['groups'])
        observed=refs['y']
    legacy = mode=='initial-release'
    prefix='release' if legacy else mode+'_multi'
    history = np.load(folder/f'{prefix}_history.npz')
    weights = json.loads((folder/f'{prefix}_weights.json').read_text())
    width = history['y'].shape[1]
    if observed.shape!=(int(cal.sum()),width):
        raise ValueError('Reference horizon count disagrees with the historical model')
    predictions = np.empty((len(ids),width))
    for arm in np.unique(arms):
        select=arms==arm
        if sum(cal[select])!=12:
            raise ValueError('Select exactly 12 reference cells per condition for the supported model')
        curves,shapes=expected_curves(history['x'],history['y'],history['groups'],early[select],pretrained)
        bank=adapt(early[select],cal[select],observed[arms[cal]==arm],curves,shapes)
        candidates=add_mixtures(bank,weights)
        predictions[select]=candidates['conditional_stack' if legacy else 'conditional_horizon']
    return ids[~cal],predictions[~cal]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,help='directory containing the frozen historical reference arrays and weights')
    parser.add_argument('mode',choices=('mcf7','initial-release','release','pulse'))
    parser.add_argument('pilots',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--references',type=Path)
    a=parser.parse_args()
    ids,p=predict(a.folder,a.mode,a.pilots,a.references)
    np.savez_compressed(a.output,ids=ids,p=p)
