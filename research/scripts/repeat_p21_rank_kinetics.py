"""Fit two p21 experts on historical cells and evaluate the known development cohorts."""
import inspect
import io
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_probability109 import LEVELS, empirical_errors, lab_weights
from repeat_p21_probability109_issue import SOURCE, checked, stream_packet
from repeat_p21_probability109_originals import GROUPS
from repeat_p21_probability_review import remote
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def fit_weight(rank, booster, y, site, selected=None):
    keep = (site < 2) & np.isfinite(y)
    if selected is not None:
        keep &= site == selected
    mass = lab_weights(site[keep])
    solutions = []
    for w in np.arange(101) / 100:
        delta = y[keep, None] - w * rank[keep] - (1 - w) * booster[keep]
        pin = np.maximum(LEVELS * delta, (LEVELS - 1) * delta).mean(1)
        objective = float(mass @ pin + .004 * (w - .5)**2)
        solutions.append((objective, abs(w - .5), w))
    return min(solutions)[2]


def evaluate_field(cube, y, names, original_end, draws):
    valid = np.isfinite(y)
    delta = y[valid, None, None] - cube[valid]
    loss = np.maximum(LEVELS * delta, (LEVELS - 1) * delta).mean(2)
    means = loss.mean(0)
    n = len(loss)
    rng = np.random.default_rng(109202612)
    batches = []
    for start in range(0, draws, 64):
        counts = rng.multinomial(n, np.full(n, 1/n), size=min(64, draws-start))
        batches.append(counts @ loss / n)
    samples = np.concatenate(batches)
    report = dict(issued=len(y), observed=n, scores=dict(zip(names, means.tolist())))
    for key, end in [('historical_field', original_end), ('all', len(names))]:
        best = int(np.argmin(means[1:end])) + 1
        advantage = samples[:, 1:end].min(1) - samples[:, 0]
        report[key] = dict(strongest=names[best], methods=end, best=float(means[best]), candidate=float(means[0]),
            rank=int(1 + np.sum(means[1:end] < means[0] - 1e-12)), gain=float(means[best]-means[0]),
            cell_95=np.quantile(advantage, [.025,.975]).tolist())
    report['ablations'] = {name:dict(gain=float(means[i]-means[0]),
        cell_95=np.quantile(samples[:,i]-samples[:,0],[.025,.975]).tolist())
        for i,name in enumerate(names) if name.startswith('without_kinetics')}
    return report


def train(early, plain, rank, y, sites, folds):
    if np.isfinite(y[sites >= 2]).any():
        raise ValueError('Receiving outcomes in historical training packet')
    learned = empirical_errors(early, y, sites, folds)
    ablated = empirical_errors(plain, y, sites, folds)
    ws = [fit_weight(rank, learned, y, sites, selected) for selected in (None, 0, 1)]
    ws.append(fit_weight(rank, ablated, y, sites))
    return dict(weights=np.array(ws), learned=learned, plain=ablated)


def run(studies, backup, repo):
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint, verify_signed_receipt
    root = studies/'2026-12-07-repeat-erk-akt-feasibility/p53'
    stage = root/'p21_probability109'
    area = root/'p21_rank_kinetics_development'
    area.mkdir(exist_ok=True)
    original = json.loads((stage/'issue_restore.json').read_text())
    population = json.loads((stage/'population/verified.json').read_text())
    key = signer_fingerprint(backup/'signing/recovery_ed25519.pub')
    for proof in (original,population):
        verify_signed_receipt(Path(proof['snapshot']),key)
    signed = Path(original['snapshot'])/'data/family109'
    pop = Path(population['snapshot'])/'data'
    main = json.loads(checked(signed/'issued.json', original['registered']).read_text())
    conv = json.loads(checked(signed/'conventional.json', main['conventional']).read_text())
    supplemental = json.loads(checked(signed/'no_kinetic_features/issued.json',original['supplement']).read_text())
    calibration = signed/'conventional'
    with np.load(checked(calibration/'training.npz',conv['training'])) as b:
        ids, sites, folds, y = [b[k] for k in ('ids','site','fold','y')]
    with np.load(checked(calibration/'historical.npz',conv['groups']['historical']['output'])) as b:
        np.testing.assert_equal(b['ids'],ids)
        early = b['historical_boost']
    identity = json.loads((signed/'no_kinetic_features/source.json').read_text())
    with np.load(checked(signed/'no_kinetic_features/source.npz',identity['output'])) as b:
        plain = b['historical_boost']
    rank = np.empty((len(ids),9))
    populations = {}
    source = json.loads((pop/'development/issued.json').read_text())['groups']
    receivers = json.loads(checked(pop/'banks/issued.json',population['issued']).read_text())['groups']
    for j,g in enumerate(SOURCE + GROUPS):
        positions = sites == j
        path = (checked(pop/'development'/(g+'_issued.npz'),source[g]['bank']) if j < 2
                else checked(pop/'banks'/(g+'.npz'),receivers[g]['output']))
        with np.load(path) as b, np.load(checked(calibration/(g+'.npz'),conv['groups'][g]['output'])) as c:
            np.testing.assert_equal(b['ids'],ids[positions])
            np.testing.assert_equal(c['ids'],ids[positions])
            names = b['names'].tolist()
            scaled = (b['forecasts'] - c['last'][:,None,None]) / c['scale'][:,None,None]
            rank[positions] = scaled[:,names.index('direct_rank_fluorescence_boost')]
            if j >= 2:
                populations[g] = (['population_'+s for s in names],scaled)
    adapter = studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    header = 'import sys,io,json,numpy as np\nLEVELS=np.arange(1,10)/10\n'
    fit_program = header + '\n'.join(inspect.getsource(f) for f in (lab_weights,empirical_errors,fit_weight,train))
    fit_program += "\nwith np.load(io.BytesIO(sys.stdin.buffer.read())) as b: z=train(**dict(b))\nout=io.BytesIO();np.savez_compressed(out,**z);sys.stdout.buffer.write(out.getvalue())\n"
    trainfile = area/'historical_fit.npz'
    if not trainfile.exists():
        raw = remote(adapter,fit_program,'historical_fit',stream_packet(early=early,plain=plain,rank=rank,y=y,sites=sites,folds=folds))
        with np.load(io.BytesIO(raw)) as b:save_npz(trainfile,dict(b))
    with np.load(trainfile) as b:
        weights=b['weights']; learned=b['learned']; ablated=b['plain']
    totals = json.loads((stage/'population/results.json').read_text())['groups']
    primary = json.loads((stage/'results.json').read_text())['groups']
    score_program = header + inspect.getsource(evaluate_field)
    score_program += "\nwith np.load(io.BytesIO(sys.stdin.buffer.read())) as b:z=evaluate_field(b['q'],b['y'],b['names'].tolist(),int(b['boundary']),4096)\nprint(json.dumps(z,allow_nan=False))\n"
    result = {}; forecast_hashes = {}
    for j,g in enumerate(GROUPS,start=2):
        sitespecific = np.flatnonzero(sites==j)
        by_id = dict(zip(ids[sitespecific],range(len(sitespecific))))
        popnames,popq = populations[g]
        endpoint = checked(stage/'outcomes'/(g+'.npz'),primary[g]['matched']['outcome'])
        with np.load(endpoint) as b:
            np.testing.assert_equal(b['ids'],ids[sitespecific]); target=b['target']
        result[g] = {}
        for c in ('matched','full'):
            name=g+'_'+c+'.npz'
            with np.load(checked(signed/'issued'/name,main['files']['issued/'+name])) as b, np.load(
                    checked(signed/'no_kinetic_features'/name,supplemental['files'][name])) as whole:
                np.testing.assert_equal(b['ids'],whole['ids'])
                ix=np.array([by_id[v] for v in b['ids']]); pos=sitespecific[ix]
                names=b['names'].tolist()+['whole_kinetic_feature_removal']+popnames
                base=np.concatenate([b['normalized'],whole['normalized'][:,None,:],popq[ix]],axis=1)
                np.testing.assert_allclose(learned[pos],base[:,names.index('historical_boost_historically_calibrated')],rtol=0,atol=1e-12)
                r=rank[pos]; k=learned[pos]; ab=ablated[pos]
                def blend(w, expert):return w*r+(1-w)*expert
                variants={'without_kinetics_fixed':blend(weights[0],ab),'without_kinetics_refit':blend(weights[3],ab),
                    'equal_rank_blend':blend(.5,k),'harvard_weight':blend(weights[1],k),'darmstadt_weight':blend(weights[2],k)}
                cube=np.concatenate([blend(weights[0],k)[:,None,:],base,np.stack(list(variants.values()),axis=1)],axis=1)
                labels=['candidate']+names+list(variants)
                norm_y=(target[ix]-b['last'])/b['scale']
                packet=area/(g+'_'+c+'_predictions.npz')
                new_names=['candidate']+list(variants)
                save_npz(packet,dict(ids=b['ids'],names=np.array(new_names),quantiles=LEVELS,
                    normalized=cube[:,[labels.index(n) for n in new_names]],last=b['last'],scale=b['scale']))
                forecast_hashes[g+'/'+c]=digest(packet)
            out=area/(g+'_'+c+'.json')
            if not out.exists():
                reviewed=json.loads(remote(adapter,score_program,'development',stream_packet(q=cube,y=norm_y,names=np.array(labels),boundary=len(names)+1)))
                save_json(out,reviewed)
            reviewed=json.loads(out.read_text())
            with np.load(packet) as recorded:
                # Reconstruct each newly issued point score with an alternate
                # identity from the saved forecast and observed target.
                known=np.isfinite(norm_y);d=norm_y[known,None,None]-recorded['normalized'][known]
                restored=(np.abs(d)/2+(LEVELS-.5)*d).mean(axis=(0,2))
                np.testing.assert_allclose(restored,[reviewed['scores'][n] for n in new_names],rtol=0,atol=1e-12)
            for label in names:
                np.testing.assert_allclose(reviewed['scores'][label],totals[g][c]['metrics'][label]['normalized_pinball'],rtol=0,atol=1e-12)
            result[g][c]=reviewed
    summary=dict(weights=dict(zip(['candidate','harvard','darmstadt','without_kinetics'],weights.tolist())),
        groups=result,fit=digest(trainfile),development=True,design_informed_by_receiving_scores=True,
        registered_release=original['sha256'],population_release=population['release'],registration=digest(repo/'docs/repeat_p21_rank_kinetics_development.md'))
    save_json(area/'results.json',summary)
    save_json(repo/'results/repeat_p21_rank_kinetics_development.json',summary)
    save_json(area/'forecast_files.json',dict(scores=digest(area/'results.json'),forecasts=forecast_hashes))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:4]))
