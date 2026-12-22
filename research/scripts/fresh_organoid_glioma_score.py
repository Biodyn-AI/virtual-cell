"""Score preregistered glioma donor-growth predictions on identical gene and patient panels."""
import itertools
import re
import numpy as np
from scipy.stats import rankdata


def donor_name(value):
    match=re.fullmatch(r'(G[0-9]+)(?:_L)?',str(value).strip().upper())
    return match.group(1) if match else None


def top_membership(values,budget):
    # At a shared boundary every tied gene receives the same inclusion probability.
    boundary=np.partition(values,budget-1)[budget-1]
    below=values<boundary;ties=values==boundary
    return below.astype(float)+ties*((budget-int(below.sum()))/int(ties.sum()))


def centered_rho(x,y,axis):
    a=rankdata(x,axis=axis);b=rankdata(y,axis=axis)
    a-=a.mean(axis=axis,keepdims=True);b-=b.mean(axis=axis,keepdims=True)
    scale=np.sqrt((a*a).sum(axis=axis)*(b*b).sum(axis=axis))
    return np.divide((a*b).sum(axis=axis),scale,out=np.zeros_like(scale),where=scale>0)


def evaluate(truth,prediction,top=100):
    truth=np.asarray(truth);prediction=np.asarray(prediction)
    if truth.ndim!=2 or truth.shape!=prediction.shape or not len(truth) or truth.shape[1]<2:
        raise ValueError('Each donor needs the same observed and forecast target panel')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():raise ValueError('Nonfinite matched matrix')
    if np.any(np.ptp(truth,axis=1)==0):raise ValueError('A screen contains no variation across targets')
    budget=min(top,truth.shape[1]);per= centered_rho(truth,prediction,1)
    overlaps=[float(top_membership(y,budget)@top_membership(p,budget)) for y,p in zip(truth,prediction)]
    out=dict(mean_rho=float(per.mean()),per_donor_rho=per.tolist(),mean_top_overlap=float(np.mean(overlaps)),per_donor_top_overlap=overlaps,budget=budget)
    if len(truth)<2:return dict(out,donor_concordance=None,gene_wise_rho=None,variable_gene_fraction=None)
    matches=0.;comparisons=0
    for i,j in itertools.combinations(range(len(truth)),2):
        dy=np.sign(truth[i]-truth[j]);dp=np.sign(prediction[i]-prediction[j]);valid=dy!=0
        matches+=np.count_nonzero(dy[valid]==dp[valid])+.5*np.count_nonzero(dp[valid]==0);comparisons+=int(valid.sum())
    observed_var=np.ptp(truth,axis=0)>0;pred_var=np.ptp(prediction,axis=0)>0
    return dict(out,donor_concordance=matches/comparisons if comparisons else None,comparable_donor_gene_pairs=comparisons,
                gene_wise_rho=float(centered_rho(truth,prediction,0)[observed_var].mean()) if observed_var.any() else None,
                variable_gene_fraction=float(pred_var.mean()))


def patient_identity(truth,prediction):
    n=len(truth)
    if n<2:return None
    def normalized_rows(matrix):
        ranked=rankdata(matrix,axis=1);ranked-=ranked.mean(axis=1,keepdims=True)
        norms=np.linalg.norm(ranked,axis=1,keepdims=True)
        return np.divide(ranked,norms,out=np.zeros_like(ranked),where=norms>0)
    # Each entry scores a measured patient against one frozen patient's RNA-derived forecast.
    similarity=normalized_rows(truth)@normalized_rows(prediction).T
    observed=float(np.diag(similarity).mean());expected=float(similarity.mean())
    exact=n<=7
    if exact:perms=np.array(list(itertools.permutations(range(n))))
    else:
        rng=np.random.default_rng(20261205);perms=np.argsort(rng.random((10000,n)),axis=1)
    null=similarity[np.arange(n),perms].mean(1)
    exceed=np.sum(null>=observed-1e-12)
    return dict(matched_minus_mean_permutation=observed-expected,
                p_one_sided=float((exceed+(not exact))/(len(null)+(not exact))),permutations=len(null),exact=exact)


def pair_advantage(proposed,comparator):
    delta=np.array(proposed)-np.array(comparator)
    if delta.ndim!=1 or not len(delta):raise ValueError('Expected paired patient results')
    rng=np.random.default_rng(20261205)
    # This interval resamples patients. The many screened genes are not independent patients.
    bootstrap=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(axis=1)
    return dict(mean_difference=float(delta.mean()),donor_wins=int((delta>0).sum()),donor_ties=int((delta==0).sum()),n_patients=len(delta),
                paired_bootstrap_95=np.quantile(bootstrap,[.025,.975]).tolist() if len(delta)>1 else None)


def load_forecasts(study):
    import json
    from organoid_trplet import digest
    seal=json.loads((study/'global_seal.json').read_text())
    for name,value in seal['files'].items():
        if digest(study/name)!=value:raise ValueError(f'Frozen forecast changed: {name}')
    ids=np.asarray(seal['ids']);forecasts={}
    for name in ['empirical.npz','cns_predictions.npz']:
        with np.load(study/name) as b:
            np.testing.assert_array_equal(b['ids'],ids)
            forecasts.update({str(m):(b['genes'],v) for m,v in zip(b['methods'],b['values'])})
    with np.load(study/'weke/native-forecasts.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids)
        forecasts['WEKE_effect']=(b['genes'],b['original_effect']);forecasts['WEKE_essentiality_probability']=(b['genes'],-b['original_p'])
    with np.load(study/'trplet/canonical/new_organoid_predictions.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids);forecasts['TrPLet']=(b['genes'],b['p'])
    with np.load(study/'nomination_fresh_glioma.npz') as b:
        np.testing.assert_array_equal(b['ids'],ids)
        for k in ('broad_individual','broad_static'):forecasts['nomination_'+k]=(b['genes'],-b[k])
    return ids,forecasts


def score_panel(screen,profile,predictions,ids,include_trplet=True,donor_subset=None):
    from organoid_trplet_score import axis_map
    all_donors,sgenes,y=screen
    matches={identifier.split('_',1)[1]:i for i,identifier in enumerate(ids) if identifier.startswith(profile+'_')}
    donors=sorted(set(all_donors)&set(matches))
    if donor_subset is not None:donors=sorted(set(donors)&set(donor_subset))
    if not donors:return None
    methods={k:v for k,v in predictions.items() if include_trplet or k!='TrPLet'}
    genes=sorted(set(sgenes).intersection(*(set(g) for g,_ in methods.values())))
    rows=axis_map(all_donors,donors);columns=axis_map(sgenes,genes);target=y[np.ix_(rows,columns)]
    common=np.isfinite(target).all(0);target=target[:,common];genes=np.array(genes)[common]
    if len(genes)<2:return None
    qrows=[matches[d] for d in donors];metrics={}
    for method,(gene_axis,values) in methods.items():
        prediction=values[np.ix_(qrows,axis_map(gene_axis,genes))]
        metrics[method]=dict(evaluate(target,prediction),RNA_identity=patient_identity(target,prediction))
    comparisons={}
    for model in ['anchored_433','CNS_selected_ranking','nomination_broad_individual']:
        comparisons[model]={name:pair_advantage(metrics[model]['per_donor_rho'],values['per_donor_rho']) for name,values in metrics.items() if name!=model}
    return dict(patients=donors,genes=genes.tolist(),methods=metrics,paired_ranking=comparisons)


def compare_screens(left,right):
    from organoid_trplet_score import axis_map
    ld,lg,a=left;rd,rg,b=right
    donors=sorted(set(ld)&set(rd));genes=sorted(set(lg)&set(rg))
    if not donors or len(genes)<2:return None
    av=a[np.ix_(axis_map(ld,donors),axis_map(lg,genes))];bv=b[np.ix_(axis_map(rd,donors),axis_map(rg,genes))]
    common=(np.isfinite(av)&np.isfinite(bv)).all(0)
    if common.sum()<2:return None
    return dict(donors=donors,genes=int(common.sum()),**evaluate(av[:,common],bv[:,common]))
