"""Use RPB1 gene-body occupancy to constrain existing transient promoter gains."""
import argparse
from hashlib import sha256
import itertools
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, forecast, solve
from forecast_flat_rna_nuclear_proxies import run
from native_rna_coverage import RESULTS, read, write
from score_flat90_pol2 import region_curve
from vhcell.dusp6_feedback import ACTIVITY
from vhcell.e2f_cycle_promoters import DRIVER
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN = RESULTS.parent/'docs/POL2_TRANSIENT_PROMOTER_PROTOCOL.md'
POL2 = RESULTS/'flat90_pol2_score.json.gz'
PARENT_RUN = RESULTS/'flat90_pol2_parent_18h.json.gz'
FIT = RESULTS/'pol2_transient_promoter_fit.json.gz'


def transient_increment(current,x,predicted,observations):
    residuals = np.asarray(observations,dtype=float)-predicted
    if residuals.ndim!=2 or residuals.shape[1]!=2 or np.shape(x)!=(2,) or not np.isfinite(residuals).all():
        raise ValueError('Two donor clocks required for every normalization and omission')
    directional = residuals*x
    if not (np.all(directional>0) or np.all(directional<0)):
        return 0.
    central = residuals[0]
    delta = np.clip(.5*(central@x)/(x@x),max(-1.,-4.-current),min(1.,4.-current))
    gain = np.mean(np.abs(central))-np.mean(np.abs(central-delta*x))
    return float(delta) if gain>=.02 else 0.


def donor_design(parent):
    rhs = ConcentrationRHS(parent,dict.fromkeys(LIGANDS,0.))
    prep = preincubate(rhs,18*3600,rtol=1e-11,atol=1e-14).y[:,-1]
    sol = solve(rhs,add_ligand_bolus(rhs.species,prep,'E',1.56),[0,20,60],1e-11)
    scale = rhs.roadrunner['dusp6_activity_scale']
    driver = (sol.y[rhs.species.index(ACTIVITY)]-sol.y[rhs.species.index(DRIVER)])/scale
    return (driver[1:]-driver[0])/np.log(2.)


def fit(parent):
    source = read(POL2)
    donor = read(PARENT_RUN)
    if donor['sbml_sha256']!=sha256(parent.encode()).hexdigest() or donor['minutes']!=[0,20,60]:
        raise ValueError('Registered parent and donor differ')
    x = donor_design(parent)
    doc = libsbml.readSBMLFromString(parent)
    model = doc.getModel()
    edits,eligible = {},[]
    for gene,r in sorted(source['region_counts'].items()):
        raw = r['early_body']
        if any(v is None or v<10 for v in raw):
            continue
        eligible.append(gene)
        # The first estimate uses all six libraries and the primary library-total normalization.
        estimates = [region_curve(raw,scales,10,omit=omit)[1:] for scales,omit in
                     itertools.product((source['library_tags'],source['genome_bin_size_factors']),[None,*range(6)])]
        old_synthesis = np.log2(donor['genes'][gene]['synthesis_fold'][1:])
        parameter = model.getParameter('flat_transient_gain_'+gene)
        old = parameter.getValue()
        delta = transient_increment(old,x,old_synthesis,estimates)
        if delta:
            if parameter.setValue(old+delta)!=libsbml.LIBSBML_OPERATION_SUCCESS:
                raise ValueError('Invalid transient gain for '+gene)
            edits[gene] = dict(old_gain=old,increment=delta,new_gain=old+delta,observed_primary=estimates[0],
                               full_body_log2=region_curve(r['full_body'],source['library_tags'],10)[1:])
    xml = libsbml.writeSBMLToString(doc) if edits else parent
    return xml,dict(eligible=eligible,edits=edits,design_per_gain=x.tolist(),source_sha256=sha256(POL2.read_bytes()).hexdigest(),
                    parent_sha256=donor['sbml_sha256'],plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                    code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),candidate_sha256=sha256(xml.encode()).hexdigest())


def full_donor_error(predictions, observed, genes):
    return float(np.mean([abs(np.log2(predictions[g]['synthesis_fold'][i])-observed[g][i])
                          for g in genes for i in (1,2)])) if genes else None


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('export',type=Path)
    args = cli.parse_args()
    parent,_ = build_research_profile(background(),'flat90-transient',RESULTS)
    xml,record = fit(parent)
    args.export.write_text(xml)
    digest = record['candidate_sha256']
    donor = run(args.export,digest,series='GSE94062',minutes=[0,20,60],withdrawal_h=18,dose_nM=1.56)
    target = run(args.export,digest)
    late = forecast(xml,sorted(target['genes']),'GSE282654',protocol=(18,1.56,[0,1440]),paired=True)
    observed = read(POL2)['observed_log2']
    original = read(PARENT_RUN)['genes']
    record['donor_full_model_errors'] = {
        region:{subset:{arm:full_donor_error(values,observed[region], [g for g in genes if observed[region][g][1] is not None])
                        for arm,values in [('parent',original),('candidate',donor['genes'])]}
                for subset,genes in [('eligible',record['eligible']),('changed',list(record['edits']))]}
        for region in ('early_body','full_body')}
    for label,body in [('donor',donor),('carrera',target),('24h',late)]:
        path = RESULTS/('pol2_transient_'+label+'.json.gz')
        write(path,body)
        record[label+'_sha256'] = sha256(path.read_bytes()).hexdigest()
    write(FIT,record)
