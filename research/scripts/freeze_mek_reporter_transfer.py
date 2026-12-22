"""Calibrate a conditional PD-only sensitivity using the native ppERK response and a published KTR assay."""
import argparse
import gzip
from hashlib import sha256
import json
from math import log10
from pathlib import Path

import numpy as np

from freeze_lincs_mek_inhibitors import RESIDUALS, ROOT


def assign_residuals(ten_nm, hundred_nm, doses_um, model_fractions):
    choices = {}
    for dose in doses_um:
        if dose < .01:
            raise ValueError('Concentration is below the supported interpolation range')
        weight = min(1., log10(dose/.01))
        target = ten_nm*(1-weight)+hundred_nm*weight
        retention = min(model_fractions, key=lambda x:(abs(model_fractions[x]-target), -x))
        choices[str(dose)] = dict(target_reporter_fraction=target, residual=retention)
    return choices


def read_graph(path):
    from PIL import Image
    body = path.read_bytes()
    if sha256(body).hexdigest() != '7a974cdca52442216ef18101219f7c25a473b8c8213ebc24e8f7cc72d1dd7f7b':
        raise ValueError('Unrecognized supplementary graph')
    source = Image.open(path).convert('RGBA')
    rgb = Image.new('RGB',source.size,'white')
    rgb.paste(source,mask=source.getchannel('A'))
    pixels = np.asarray(rgb,dtype=int)
    # The figure's 72, 84 and 96 minute tick marks are at columns 263, 297 and 331.
    centroids = {'mock':(0,0,0),'stimulated':(222,103,52),'10nM':(235,168,6),'100nM':(110,21,128)}
    bands = {'mock':(224,238),'stimulated':(132,154),'10nM':(202,215),'100nM':(210,225)}
    report = {}
    for tolerance in (30,45,60):
        for start,first in [(72,263),(84,297)]:
            points = []
            for x in range(first,332):
                ys = {}
                for name,color in centroids.items():
                    low, high = bands[name]
                    delta = np.max(np.abs(pixels[low:high+1,x]-color),axis=1)
                    indices = np.flatnonzero(delta<=tolerance)
                    if len(indices):
                        ys[name] = float(np.mean(indices)+low)
                if set(ys) == set(centroids):
                    if ys['mock']<=ys['stimulated']:
                        raise ValueError('Invalid calibrated reporter scale')
                    points.append({**ys, 'x':x, **{k+'_fraction':(ys['mock']-ys[k])/(ys['mock']-ys['stimulated'])
                                  for k in ('10nM','100nM')}})
            if len(points) < (332-first)//4:
                raise ValueError('Too few evaluable columns in the reporter curves')
            report[f'{start}_96_tol{tolerance}'] = dict(points=points,range={k:[
                    float(f([p[k+'_fraction'] for p in points])) for f in (np.min,np.median,np.max)]
                    for k in ('10nM','100nM')})
    return report


def simulate():
    import libsbml
    from forecast_benary_single_cell import kinase_targets
    from simulate_egfr_kinase_block import background, solve, build_research_profile, LIGANDS, ConcentrationRHS, protein_weights
    from vhcell.preincubation import add_ligand_bolus

    xml,_=build_research_profile(background(),'flat90-pol2',ROOT/'results')
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    rates=kinase_targets(model)['MEK']
    rhs=ConcentrationRHS(xml,{k:0. for k in LIGANDS})
    weights,_=protein_weights(model,rhs.species)
    starved=solve(rhs,rhs.initial_state,[0,1440],1e-8).y[:,-1]
    incoming=add_ligand_bolus(rhs.species,starved,'E',3.12)
    incoming=add_ligand_bolus(rhs.species,incoming,'INS',1722.)
    prepared=solve(rhs,incoming,[0,105],1e-8).y[:,-1]
    clock=[0,*range(57,82)]
    mock=weights['ppERK']@solve(rhs,starved,[0,*[105+t for t in clock]],1e-8).y[:,1:]
    measured={}
    for retention in RESIDUALS:
        for param,value in rates.values():
            rhs.roadrunner[param]=value*retention
        measured[retention]=weights['ppERK']@solve(rhs,prepared.copy(),clock,1e-8).y
    delta=measured[1.]-mock
    if np.any(delta<=0):
        raise ValueError('Simulated stimulated signal must exceed mock')
    normalized={r:(x-mock)/delta for r,x in measured.items()}
    return dict(clock_post_drug_min=clock, mock_nM_litre=mock.tolist(), ppERK_nM_litre={r:x.tolist() for r,x in measured.items()},
                normalized={r:x.tolist() for r,x in normalized.items()},
                median_fraction={r:float(np.median(x[1:])) for r,x in normalized.items()}, model_sha256=sha256(xml.encode()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('graph',type=Path)
    args=cli.parse_args()
    graph=read_graph(args.graph)
    model=simulate()
    doses=[.04,.12,.37,1.11,3.33,10.]
    mapping={key:assign_residuals(v['range']['10nM'][1],v['range']['100nM'][1],doses,model['median_fraction'])
             for key,v in graph.items()}
    payload=dict(graph=graph, simulation=model, mapping=mapping, primary='72_96_tol45',
                 protocol_sha256=sha256((ROOT/'docs/LINCS_MEK_KTR_ADDENDUM.md').read_bytes()).hexdigest(),
                 empirical_gefitinib_sha256=sha256((ROOT/'results/lincs_level3_independent.json.gz').read_bytes()).hexdigest())
    body=gzip.compress(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    target=ROOT/'results/lincs_pd0325901_ktr_conditional.json.gz'
    if target.exists() and target.read_bytes()!=body:
        raise ValueError('Different reporter-calibrated forecast was already saved')
    target.write_bytes(body)
    print(sha256(body).hexdigest())
