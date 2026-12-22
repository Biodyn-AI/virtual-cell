"""Portable inference for the calibrated 72-hour imaging pilot. No held outcomes required."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier
from scripts.repeat_live_division import feature_names, extra_history, make_panel
from scripts.repeat_live_division_predict import combine_risks
from scripts.repeat_live_clock_predict import stabilise


COLUMNS = feature_names + extra_history
BRANCHES = ('direct6', 'direct7', 'direct9', 'imminent', 'delayed')


def validate(x):
    if x.ndim != 2 or x.shape[1] != len(COLUMNS) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require a nonempty finite matrix in the expanded history schema')


@dataclass
class Forecaster:
    frames_per_hour: int
    prior: float
    positives: int
    branches: dict

    @classmethod
    def fit(cls, x, lag, frames_per_hour):
        validate(x)
        if frames_per_hour not in (2,4) or lag.shape != (len(x),) or not 48 <= x[:,0].max() <= 70:
            raise ValueError('Expected a 72 h pilot with one native event lag per row')
        y = lag > 0
        early = y & (lag <= frames_per_hour//2)
        prior = .5*(y.mean() + y[x[:,0]>=48].mean())

        def train(inputs, label, depth):
            if np.unique(label).size != 2:
                raise ValueError('Each training branch needs both outcomes')
            # Keep the frozen benchmark configuration independent of subsequent tuning.
            return XGBClassifier(max_depth=depth, learning_rate=.075, n_estimators=110,
                                 min_child_weight=5, reg_lambda=4., subsample=.85,
                                 colsample_bytree=.85, n_jobs=4, random_state=17,
                                 tree_method='hist').fit(inputs,label)

        branches = {f'direct{k}':train(x,y,k) for k in (6,7,9)}
        branches['imminent'] = train(x,early,7)
        branches['delayed'] = train(x[~early],y[~early],7)
        return cls(frames_per_hour, float(prior), int(y.sum()), branches)

    def predict(self, x):
        validate(x)
        if x[:,0].min() < 72:
            raise ValueError('Forecasts must follow the end of the pilot')
        p = {k:v.predict_proba(x)[:,1].astype(float) for k,v in self.branches.items()}
        direct = (p['direct6']+p['direct7']+p['direct9'])/3
        conditional = combine_risks(p['imminent'],p['delayed'])
        return stabilise((direct+conditional)/2,self.prior,self.positives)

    def from_history(self, spots, edges, hour, width, height, dose=-1):
        """Return {current spot ID: probability} from one field through the decision clock."""
        frame = hour * self.frames_per_hour
        if hour not in range(72,92,2) or any(t<0 or t>frame for t,*_ in spots):
            raise ValueError('Require a scheduled decision and observations through that clock only')
        # Empty future slots keep all eligible cells. No subsequent links are supplied.
        rows = make_panel(spots, edges, self.frames_per_hour, int(frame)+2*self.frames_per_hour,
                          width, height, dose, expanded=True)
        current = [r for r in rows if r['issue']==hour]
        if not current:
            return {}
        features = np.array([r['x'] for r in current], dtype=np.float32)
        return dict(zip((r['key'] for r in current),self.predict(features)))

    def save(self, folder):
        folder.mkdir(parents=True,exist_ok=False)
        for key in BRANCHES:
            self.branches[key].save_model(folder/(key+'.ubj'))
        config = dict(columns=COLUMNS, frames_per_hour=self.frames_per_hour, prior=self.prior,
                      positives=self.positives)
        (folder/'config.json').write_text(json.dumps(config,indent=2)+'\n')

    @classmethod
    def load(cls, folder):
        config = json.loads((folder/'config.json').read_text())
        if config.pop('columns') != COLUMNS:
            raise ValueError('Unrecognized input columns')
        branches = {}
        for key in BRANCHES:
            model = XGBClassifier(n_jobs=1)
            model.load_model(folder/(key+'.ubj'))
            branches[key] = model
        return cls(branches=branches,**config)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder = cli.parse_args().folder
    with np.load(folder/'pilot.npz') as training:
        fitted = Forecaster.fit(training['x'], training['lag'], 2 if folder.name=='Granada' else 4)
    fitted.save(folder/'model')
    received = Forecaster.load(folder/'model')
    with np.load(folder/'query.npz') as query, np.load(folder/'candidate.npz') as bank:
        x = query['x']
        expected = bank['prob'][:,bank['names'].tolist().index('adaptive_phase')]
        for t in np.unique(x[:,0]):
            keep = x[:,0]==t
            np.testing.assert_array_equal(received.predict(x[keep]),expected[keep])
        print(folder.name,len(x),'forecasts reproduced exactly',flush=True)
