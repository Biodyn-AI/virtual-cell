"""Test whether state-dependent clearance accounts for the model's late total FZR1 decrease."""
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite, log, log2
from pathlib import Path

import libsbml

from simulate_fzr1_protein import FORECAST, ROOT, SOURCE, balanced_partition, simulate


def measured_ratio(rows,gene,accession,hour):
    matches = [r for r in rows if r['Index']==gene]
    if len(matches)!=1 or matches[0]['ProteinID']!=accession:
        return None
    egf,pbs = (float(matches[0][f'{arm}_{hour}hr']) for arm in ('egf','pbs'))
    if not all(isfinite(v) and v>0 for v in (egf,pbs)):
        raise ValueError('A finite positive pair of assay channels is required')
    return egf/pbs


def equal_loss(xml, half_hours, target):
    doc = libsbml.readSBMLFromString(xml)
    m = doc.getModel()
    # Equal loss yields d(active+inactive)/dt = birth - k*(active+inactive) exactly.
    # Re-solve the initial split so the individual pools also start balanced.
    decay = log(2.)/(3600*half_hours)
    k = {p:m.getParameter(p).getValue() for p in ('k372_1','k372_2','k373_1','k373_2')}
    k.update(k374=decay,k376=decay)
    cyclin = sum(m.getSpecies(s).getInitialConcentration() for s in ('Ma','Mb'))
    split = balanced_partition(target,decay,cyclin,k)
    for p in ('k374','k376'):
        if m.getParameter(p).setValue(decay)!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not set common Cdh1 clearance')
    for name,field in [('Cdh1a','active_nM'),('Cdh1i','inactive_nM')]:
        if m.getSpecies(name).setInitialConcentration(split[field])!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Could not set the balanced partition')
    return libsbml.writeSBMLToString(doc)


def run(parent_path,export,ms):
    old = json.loads(FORECAST.read_bytes())
    prior = old['scenarios']['whole_cell_in_nucleus']
    if sha256(parent_path.read_bytes()).hexdigest()!=prior['model_sha256']:
        raise ValueError('Require the archived FZR1 calibration')
    protein = json.loads(SOURCE.read_bytes())['ancestry']['human_basal_protein']['FZR1']
    total = prior['calibration']['calibrated_copies']/prior['calibration']['copies_per_nM']
    candidate = equal_loss(parent_path.read_text(),protein['basal_half_hours'],total)
    export.write_text(candidate)
    forecast = simulate(candidate,True)
    responses = {label:r['forecast']['egf_vehicle_fold'] for label,r in old['scenarios'].items()}
    responses['equal_clearance'] = forecast['egf_vehicle_fold']
    if max(abs(v-1) for v in responses['equal_clearance']['FZR1_nuclear_nM'])>1e-8:
        raise ValueError('Equal clearance fails the common birth and common total-stock identity')
    expected = json.loads((ROOT/'results/myc_mclean_tmt_24h.json').read_bytes())['files']['gene']['sha256']
    if sha256(ms.read_bytes()).hexdigest()!=expected:
        raise ValueError('Changed McLean gene assay')
    with ms.open() as stream:
        rows = list(csv.DictReader(stream,delimiter='\t'))
    comparisons = {}
    for gene,source,stock in [('FZR1','Q9UM11','FZR1_nuclear_nM'),('SKP2','Q13309','Skp2')]:
        comparisons[gene] = {}
        for i,h in enumerate((1,24),1):
            observed = measured_ratio(rows,gene,source,h)
            models = {label:r[stock][i] for label,r in responses.items()}
            comparisons[gene][str(h)] = dict(measured=observed, predictions=models,absolute_log2_error=None if observed is None else {
                label:abs(log2(value/observed)) for label,value in {**models,'constant':1.}.items()})
    return dict(previous_forecast_sha256=sha256(FORECAST.read_bytes()).hexdigest(), assay_sha256=expected,
                equal_loss_sbml_sha256=sha256(candidate.encode()).hexdigest(), simulation=forecast, comparison=comparisons,
                scope='Equal state-specific loss chosen after viewing FZR1. The original SKP2 forecasts were already sealed. One TMT channel per culture condition.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('prior','export','ms'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    report = run(args.prior,args.export,args.ms)
    with (ROOT/'results/fzr1_equal_clearance.json').open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
