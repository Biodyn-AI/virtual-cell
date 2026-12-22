"""Rank uncommon organoid dependencies by empirical historical prediction errors."""
import argparse
import json
from pathlib import Path
import numpy as np


def estimate_probability(point, residuals):
    count = np.isfinite(residuals).sum(0)
    if np.any(count==0):
        raise ValueError('Missing historical residuals for a target')
    hits = np.zeros_like(point,dtype=int)
    for row in residuals:
        hits += (point + row < -.5)
    return hits / count


def top_indices(score, point, genes, budget):
    return np.array([np.lexsort((genes,row,-s))[:budget] for s,row in zip(score,point)])


def swapped_precision(match, tissues):
    # The marginal of a uniform within-tissue derangement for each donor is uniform
    # among all other donors of its tissue, so the exact expectation needs no sampling.
    point,swapped = [],[]
    for label in np.unique(tissues):
        index = np.flatnonzero(tissues==label)
        if len(index)<2:
            continue
        block = match[np.ix_(index,index)]
        diagonal = block.diagonal()
        point.extend(diagonal)
        swapped.extend((block.sum(axis=1)-diagonal)/(len(index)-1))
    return dict(donors=len(point),matched=float(np.mean(point)),swapped=float(np.mean(swapped)),
                difference=float(np.mean(point)-np.mean(swapped)))


def budget_scores(truth, point, static, previous, genes, tissue, residual, static_residual, prevalence):
    truth = truth<-.5
    kmax=250
    static = np.broadcast_to(static,point.shape)
    frequency = np.broadcast_to(prevalence,point.shape)
    candidate = 'individual_probability'
    predictions = {
        candidate:top_indices(estimate_probability(point,residual),point,genes,kmax),
        'static_probability':top_indices(estimate_probability(static,static_residual),static,genes,kmax),
        'training_frequency':top_indices(frequency,static,genes,kmax),
        'unmodified_genome_point':top_indices(-point,point,genes,kmax)}
    for name,p in previous:
        predictions['point_'+name] = top_indices(-p,p,genes,kmax)
    report = {}
    n=len(truth)
    bootstrap = np.random.default_rng(998659).multinomial(n,np.full(n,1/n),4000)
    for budget in (25,100,250):
        methods = {}
        for name,ids in predictions.items():
            # Rows of match represent the donor with the measured screen; columns
            # identify the donor whose RNA was used to nominate genes.
            match = truth[:,ids[:,:budget]].mean(axis=2)
            observed = match.diagonal()
            methods[name]=dict(precision=float(observed.mean()),per_donor_hits=np.rint(observed*budget).astype(int).tolist(),
                               within_tissue=swapped_precision(match,tissue))
        others = [name for name in methods if name!=candidate]
        rivals = np.array([methods[name]['per_donor_hits'] for name in others],dtype=float)/budget
        mine = np.array(methods[candidate]['per_donor_hits'],dtype=float)/budget
        top = int(rivals.mean(1).argmax())
        gain = (bootstrap@mine - (bootstrap@rivals.T).max(1))/n
        report[str(budget)]=dict(methods=methods,top_competitor=others[top],
             rank=1+int(np.sum(rivals.mean(1)>mine.mean()+1e-12)),
             gain=float(mine.mean()-rivals[top].mean()),gain_ci95=np.quantile(gain,[.025,.975]).tolist())
    return report


def evaluate(root,frequency_cap=.5):
    from organoid_gene_shrinkage_score import dome_data
    from organoid_adherent_score import verify_forecasts
    from organoid_adherent_transfer import STUDY,registry
    from organoid_trplet_score import axis_map
    from organoid_trplet import digest
    studies=root/'analyses'
    fit=studies/'2026-12-05-organoid-recipient-current36'
    src=studies/'2026-12-05-organoid-gene-shrinkage/training.npz'
    with np.load(src) as z:
        full_genes=z['genes']; train=z['truth']; static_res=train-z['anchors'];res=static_res-z['deviation']*float(z['slope'])
    frequency=np.nansum(train<-.5,axis=0)/np.isfinite(train).sum(0)
    eligible=frequency<=frequency_cap
    dome,point,static,t,valid=dome_data(root,full_genes)
    if not valid.all():raise ValueError('Dome eligible genes changed')
    h=studies/STUDY
    verify_forecasts(h)
    if digest(h/'outcomes.npz')!=json.loads((h/'outcome_receipt.json').read_text())['sha256']:
        raise ValueError('Adherent measurements differ from archive')
    with np.load(h/'outcomes.npz') as y:
        raw=y['outcomes'];symbols=y['genes'];ids=y['ids']
        samples=registry(root).loc[ids]
        keep=samples.primary.to_numpy()
    with np.load(fit/'training.npz') as tr:
        held=tr['held_models']; held=held[held!='ACH-003330']
        groups=tr['groups'][axis_map(tr['ids'],held)];units=np.unique(groups)
    output={}
    for panel,earlier in [('project','all'),('shared','published')]:
        with np.load(h/(panel+'_forecasts.npz')) as bank:
            if not np.array_equal(bank['ids'],ids):raise ValueError('Donor ID mismatch')
            genes=bank['genes']; idx=axis_map(full_genes,genes)
            mask=eligible[idx]; genes=genes[mask]; idx=idx[mask]
            values=bank['forecasts'][:,keep][:,:,mask]
            names=bank['methods'].tolist()
        dep=raw[keep][:,axis_map(symbols,genes)]
        if not np.isfinite(dep).all() or not np.isfinite(dome[:,idx]).all():
            raise ValueError('Missing measured outcomes in the common nomination panel')
        def run(truth,p,s,others,labels):
            return dict(donors=len(truth),genes=len(genes),measured_events=int((truth<-.5).sum()),
                        budgets=budget_scores(truth,p,s,others,genes,labels,res[:,idx],static_res[:,idx],frequency[idx]))
        output['adherent_'+panel]=run(dep,values[names.index('anchored_433')],values[names.index('static_433')],zip(names,values),samples.tissue.to_numpy()[keep])
        def dome_previous():
            for name in ('forecast.npz','anchor_forecast.npz','robustness_forecast.npz'):
                with np.load(fit/earlier/name) as b:
                    rows=axis_map(b['units'],units)
                    if not np.array_equal(b['tissue'][rows],t):
                        raise ValueError('Dome donor order differs')
                    cols=axis_map(b['genes'],genes)
                    vals=b['forecasts']
                    for method,v in zip(b['methods'],vals):
                        yield str(method),v[np.ix_(rows,cols)]
        output['dome_'+panel]=run(dome[:,idx],point[:,idx],static[idx],dome_previous(),t)
    dest=studies/'2026-12-05-organoid-uncommon'
    dest.mkdir(exist_ok=True)
    suffix='' if frequency_cap==.5 else '_'+str(round(frequency_cap*100))+'pct'
    (dest/('scores'+suffix+'.json')).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(dest/('portable'+suffix+'.npz'),genes=full_genes[eligible],residuals=res[:,eligible],
                        frequency=frequency[eligible],training_donors=len(train))


def predict(parameters,query,destination,budget,ranking):
    with np.load(parameters) as fit, np.load(query) as q:
        if 'mode' in q and str(q['mode'])!='anchored_433':
            raise ValueError('The uncertainty model requires the anchored_433 point forecast')
        axis={g:i for i,g in enumerate(q['genes'])}
        if len(axis)!=len(q['genes']) or not set(fit['genes'])<=axis.keys():
            raise ValueError('Expected unique target genes covering the uncommon panel')
        genes=fit['genes'];point=q['fitness'][:,[axis[g] for g in genes]]
        if not (0<budget<=len(genes)) or not np.isfinite(point).all():
            raise ValueError('Invalid nomination budget or forecast')
        score=estimate_probability(point,fit['residuals'])
        ranking_score = -point if ranking=="point" else score
        selected=top_indices(ranking_score,point,genes,budget)
        np.savez_compressed(destination,ids=q['ids'],genes=genes[selected],probability=np.take_along_axis(score,selected,axis=1),
                            fitness=np.take_along_axis(point,selected,axis=1),ranking=ranking)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    tasks=parser.add_subparsers(dest='task',required=True)
    evaluation=tasks.add_parser('evaluate')
    evaluation.add_argument('root',type=Path)
    evaluation.add_argument('--frequency-cap',type=float,choices=(.1,.25,.5),default=.5)
    p=tasks.add_parser('predict')
    for arg in ('parameters','query','destination'):
        p.add_argument(arg,type=Path)
    p.add_argument('--budget',type=int,default=100)
    p.add_argument('--ranking',choices=('point','empirical'),default='point')
    args=parser.parse_args()
    if args.task=='evaluate':
        evaluate(args.root,args.frequency_cap)
    else:
        predict(args.parameters,args.query,args.destination,args.budget,args.ranking)
