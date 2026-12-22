"""Predict a dose-adjusted human RNA profile from the released SBML and frozen external donor bank."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from competitive_perturb_donor import forecast_gene
from lineage_clock import load
from simulate_palbo_rna import simulate

EXPORT_SHA={
    'MCF7':'b419b23a02714731a5eca53fafd1554e444348e27b85e422d12d6178ff839e5c',
    'T47D':'b66b53feddbef37c4415fc05a3fd0fc57fe18e1968febf9a437573d0d013eb96',
}


def predict(bank,xml,line,dose,hours):
    if line not in bank['effective_concentration']:raise ValueError('Unknown cell line')
    if not .04<=dose<=1.:raise ValueError('The tested concentration interval is 0.04 to 1 µM')
    if not hours or min(hours)<0 or max(hours)>120: raise ValueError('The tested interval is 0 to 120 hours')
    if sha256(xml.encode()).hexdigest()!=EXPORT_SHA[line]:
        raise ValueError('SBML does not match the requested cell line and released profile')
    base=simulate(xml,hours)
    genes=base['gene_order']; kd=bank['effective_concentration'][line]['concentration_uM']
    donor=bank['cell_response'][line]; by_time={}
    for hour,folds in zip(base['hours'],base['log2_treated_over_vehicle']):
        by_time[str(hour)]={g:forecast_gene(v,donor.get(g),dose,hour,kd) for g,v in zip(genes,folds)}
    return dict(cell_line=line,dose_uM=dose,calibrated_sbml_exposure_uM=.5,effective_concentration_uM=kd,
                units='log2 treated over vehicle',genes=len(genes),hours=base['hours'],predictions=by_time)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frozen',type=Path);p.add_argument('sbml',type=Path);p.add_argument('line',choices=['MCF7','T47D'])
    p.add_argument('dose_uM',type=float);p.add_argument('hours',nargs='+',type=float);p.add_argument('--out',type=Path)
    a=p.parse_args()
    data=a.sbml.read_bytes()
    xml=(gzip.decompress(data) if data.startswith(b'\x1f\x8b') else data).decode()
    body=json.dumps(predict(load(a.frozen),xml,a.line,a.dose_uM,a.hours),indent=2,allow_nan=False)+'\n'
    if a.out:a.out.write_text(body)
    else:print(body,end='')
