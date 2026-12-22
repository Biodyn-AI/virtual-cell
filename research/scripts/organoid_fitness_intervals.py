"""Estimate and test empirical intervals for donor-specific knockout fitness."""
import argparse
import json
from pathlib import Path
import numpy as np


def interval_radius(residual, coverage):
    if not 0 < coverage < 1:
        raise ValueError('Coverage must lie strictly between zero and one')
    residual = np.asarray(residual,dtype=float)
    count = np.isfinite(residual).sum(axis=0)
    # Adding infinity gives the unbounded interval when finite data cannot
    # supply the order statistic at the requested level.
    ranked = np.sort(np.where(np.isfinite(residual), np.abs(residual), np.inf),axis=0)
    ranked = np.vstack([ranked,np.full(ranked.shape[1],np.inf)])
    index = np.ceil((count+1)*coverage).astype(int)-1
    return ranked[index,np.arange(len(count))]


def donor_scores(truth, forecast, radius, coverage):
    error = abs(truth-forecast)
    observed = np.isfinite(error)
    hit = np.where(observed, error<=radius, np.nan)
    width = np.where(observed, 2*radius, np.nan)
    score = width + (2/(1-coverage))*np.maximum(0.,error-radius)
    return tuple(np.nanmean(value,axis=1) for value in (hit,width,score))


def nominations(truth, point, static, radius):
    """Compare upper-bound nominations with two rankings at the same per-donor budget."""
    bins = {name:[0,0] for name in ('upper_bound','point_matched','static_matched','point_cutoff')}
    donors = {name:[] for name in bins}
    positives = 0
    static = np.broadcast_to(static,point.shape)
    for y,p,b in zip(truth,point,static):
        targets = np.flatnonzero(np.isfinite(y))
        observed = y[targets]<-.5
        positives += int(observed.sum())
        forecast = p[targets]
        robust = np.flatnonzero(forecast+np.broadcast_to(radius,p.shape)[targets]<-.5)
        budget = len(robust)
        calls = dict(upper_bound=robust, point_cutoff=np.flatnonzero(forecast<-.5),
                     point_matched=np.argsort(forecast,kind='stable')[:budget],
                     static_matched=np.argsort(b[targets],kind='stable')[:budget])
        for method, indices in calls.items():
            bins[method][0] += len(indices)
            hits = int(observed[indices].sum())
            bins[method][1] += hits
            donors[method].append([len(indices),hits])
    report = {name:dict(selected=n,hits=hits,positives=positives,precision=hits/n if n else None,
                        recall=hits/positives if positives else None,per_donor=donors[name])
              for name,(n,hits) in bins.items()}
    if bins['upper_bound'][0]:
        n = len(truth)
        bootstrap = np.random.default_rng(998659).multinomial(n,np.full(n,1/n),4000)
        calls, hits = np.asarray(donors['upper_bound']).T
        for other in ('point_matched','static_matched'):
            difference = hits - np.asarray(donors[other])[:,1]
            totals = bootstrap@calls
            finite = totals>0
            report[other]['precision_gain_of_upper_bound_ci95'] = np.quantile(
                (bootstrap[finite]@difference)/totals[finite],[.025,.975]).tolist()
    return report


def evaluate(root):
    from organoid_gene_shrinkage_score import dome_data
    from organoid_adherent_score import verify_forecasts
    from organoid_adherent_transfer import STUDY,registry
    from organoid_trplet_score import axis_map
    from organoid_trplet import digest

    studies = root/'analyses'
    folder = studies/'2026-12-05-organoid-intervals'
    folder.mkdir(exist_ok=True)
    source = studies/'2026-12-05-organoid-gene-shrinkage/training.npz'
    with np.load(source) as training:
        genes = training['genes']
        target = training['truth']
        original = training['anchors']+float(training['slope'])*training['deviation']
        residual36 = (target-original, target-training['anchors'])
    actual, point, static, tissue, valid = dome_data(root,genes)
    if not valid.all():
        raise ValueError('Full study gene panel changed')
    residual43 = (actual-point, actual-static)
    dome = (actual,point,static,tissue)
    study = studies/STUDY
    verify_forecasts(study)
    receipt = json.loads((study/'outcome_receipt.json').read_text())
    if receipt['sha256']!=digest(study/'outcomes.npz'):
        raise ValueError('Changed adherent observations')
    with np.load(study/'outcomes.npz') as observed, np.load(study/'project_forecasts.npz') as bank:
        samples = registry(root).loc[observed['ids']]
        keep = samples.primary.to_numpy()
        if not np.array_equal(bank['ids'],samples.index) or not np.array_equal(genes,bank['genes']):
            raise ValueError('Organoid forecast axes differ')
        values = bank['forecasts']; methods=bank['methods'].tolist()
        adherent = (observed['outcomes'][keep][:,axis_map(observed['genes'],genes)],
                    values[methods.index('anchored_433'),keep],values[methods.index('static_433'),keep],
                    samples.tissue.to_numpy()[keep])
    output = {}
    selection = {}
    uncommon = np.nansum(target<-.5,axis=0) <= .5*np.isfinite(target).sum(axis=0)
    parameters = {'genes':genes}
    for size, residuals, cohorts in [(36,residual36,{'dome43':dome,'adherent12':adherent}),
                                      (43,residual43,{'adherent12':adherent})]:
        individual_residual,static_residual = residuals
        finite = individual_residual[np.isfinite(individual_residual)]
        for coverage in (.8,.9,.95):
            level = int(round(100*coverage))
            individual_radius = interval_radius(individual_residual,coverage)
            static_radius = interval_radius(static_residual,coverage)
            global_radius = interval_radius(finite.reshape(-1,1),coverage).item()
            parameters[f'individual_{size}_{level}'] = individual_radius
            parameters[f'static_{size}_{level}'] = static_radius
            parameters[f'common_{size}_{level}'] = global_radius
            for cohort, (truth,individual,base,labels) in cohorts.items():
                if level==90:
                    for mask_name, mask in [('all',np.ones(len(genes),bool)),('uncommon',uncommon)]:
                        fixed = np.broadcast_to(base,individual.shape)
                        selection[f'{size}_{cohort}_{mask_name}'] = nominations(truth[:,mask],individual[:,mask],fixed[:,mask],individual_radius[mask])
                record = {}
                weights = np.random.default_rng(998659).multinomial(len(truth),np.full(len(truth),1/len(truth)),4000)
                for name,pred,r in [('individual',individual,individual_radius),('static',base,static_radius),
                                    ('common_radius',individual,global_radius)]:
                    hit,width,score = donor_scores(truth,pred,r,coverage)
                    record[name] = dict(coverage=hit.mean(),width=width.mean(),interval_score=score.mean(),
                                        coverage_range=[hit.min(),hit.max()],per_donor_coverage=hit.tolist(),
                                        per_donor_score=score.tolist(),coverage_by_tissue={
                                            label:float(hit[labels==label].mean()) for label in np.unique(labels)})
                gains = np.array(record['static']['per_donor_score'])-record['individual']['per_donor_score']
                record['static_minus_individual_score'] = dict(value=gains.mean(),ci95=np.quantile(weights@gains/len(truth),[.025,.975]).tolist())
                output[f'{size}_{cohort}_{level}'] = record
    package = folder/'radii.npz'
    np.savez_compressed(package,**parameters)
    supports = {str(n):[int(np.isfinite(v).sum(0).min()),int(np.isfinite(v).sum(0).max())] for n,v in [(36,residual36[0]),(43,residual43[0])]}
    (folder/'scores.json').write_text(json.dumps(dict(radii_sha256=digest(package),genes=len(genes),
        calibration_counts=supports,evaluations=output,nominations=selection,uncommon_genes=int(uncommon.sum())),indent=2,allow_nan=False)+'\n')


def predict(radii, query, output, size, coverage):
    """Attach the empirical radius to a named-axis point forecast for any new donor."""
    with np.load(radii) as bank, np.load(query) as q:
        if 'mode' in q and str(q['mode'])!='anchored_433':
            raise ValueError('These radii are calibrated for the anchored_433 forecast')
        lookup = {name:i for i,name in enumerate(bank['genes'])}
        genes = q['genes']
        if len(set(genes))!=len(genes) or not set(genes)<=lookup.keys():
            raise ValueError('Expected unique target genes covered by the trained radius')
        if q['fitness'].ndim!=2 or q['fitness'].shape!=(len(q['ids']),len(genes)) or not np.isfinite(q['fitness']).all():
            raise ValueError('Invalid sample-by-target forecast')
        radius = bank[f'individual_{size}_{coverage}'][[lookup[g] for g in genes]]
        np.savez_compressed(output, ids=q['ids'],genes=genes,fitness=q['fitness'],lower=q['fitness']-radius,
                            upper=q['fitness']+radius,calibration_donors=size,nominal_coverage=coverage/100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task',required=True)
    tasks.add_parser('evaluate').add_argument('root',type=Path)
    p = tasks.add_parser('predict')
    for arg in ('radii','query','output'):
        p.add_argument(arg,type=Path)
    p.add_argument('--size',choices=[36,43],type=int,required=True)
    p.add_argument('--coverage',choices=[80,90,95],type=int,default=90)
    args = parser.parse_args()
    if args.task=='evaluate':
        evaluate(args.root)
    else:
        predict(args.radii,args.query,args.output,args.size,args.coverage)
