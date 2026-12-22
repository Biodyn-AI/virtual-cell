"""Project expansion observed in McLean imaging wells onto four native protein stocks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.integrate import solve_ivp

from fit_erk_rna_response import ROOT, background
from run_ieg_translation_demand import audit_laws, REACTIONS
from simulate_ieg_translation_metabolism import EXTRA_REACTIONS
from vhcell.ieg_protein import read_observables, protein_observers
from vhcell.myc_protein_kinetics import apply_myc_protein_kinetics_sbml
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

GENES = ('MYC','ATR','EIF4EBP1','GRB2')
TRACKS_SHA = '96949905ca2435ce687bbae058a32509ad57a6768d9ab9eb8dad4142b4a27557'


def integrate_observer(replacement, hours, growth):
    """Solve each growth interval independently so rate discontinuities coincide with solver boundaries."""
    hours, growth = np.asarray(hours), np.asarray(growth)
    if growth.ndim!=2 or len(hours)!=len(growth)+1 or np.any(np.diff(hours)<=0) or not np.isfinite(growth).all():
        raise ValueError('Expected finite growth rates on increasing intervals')
    initial = np.ones((growth.shape[1],len(replacement(hours[0]))))
    ratios = [initial]
    for start,end,rate in zip(hours[:-1],hours[1:],growth):
        def derivative(hour, flat):
            ratio = flat.reshape(initial.shape)
            renewal = replacement(hour)
            if np.any(renewal<0) or not np.isfinite(renewal).all():
                raise ValueError('Invalid fractional protein replacement')
            return (renewal*(1-ratio)-rate[:,None]*ratio).ravel()
        solution = solve_ivp(derivative,(start,end),ratios[-1].ravel(),method='DOP853',rtol=1e-10,atol=1e-12)
        if not solution.success or solution.t[-1]!=end or np.any(solution.y[:,-1]<=0):
            raise ValueError('Growth observation projection failed')
        ratios.append(solution.y[:,-1].reshape(initial.shape))
    return np.array(ratios)


def relative_counts(tracks, metrics):
    import pandas as pd
    if sha256(tracks.read_bytes()).hexdigest()!=TRACKS_SHA:
        raise ValueError('McLean live-cell tracks changed')
    prior = json.loads((ROOT/'results/myc_assay_contexts.json').read_bytes())
    if sha256(metrics.read_bytes()).hexdigest()!=prior['sha256']['mclean_image_metrics.csv']:
        raise ValueError('Released plate endpoints changed')
    cols = ['treatment','Metadata_Plate','Metadata_Field','ImageNumber']
    counts = Counter()
    with ZipFile(tracks) as archive, archive.open('LigandCombination_LCimagingTracks.csv') as stream:
        for block in pd.read_csv(stream,usecols=cols,chunksize=150000):
            sub = block[block.treatment.isin(('EGF','PBS')) & (block.ImageNumber<=49)]
            counts.update(sub.groupby(cols).size().to_dict())
    frame = pd.DataFrame([(*k,v) for k,v in counts.items()],columns=[*cols,'n'])
    # Identical to the authors' 30-minute frames and field-specific T0 denominators.
    starts = frame[frame.ImageNumber==1].set_index(cols[:3]).n
    frame = frame.join(starts.rename('n0'),on=cols[:3],validate='many_to_one')
    if frame.n0.isna().any():
        raise ValueError('Missing initial field')
    frame['relative'] = frame.n/frame.n0
    frame['well'] = frame.Metadata_Field.str.split('_').str[0]
    measured = pd.read_csv(metrics).set_index(['Treatment','Plate']).Replicate_Cell_Count
    trajectory = {}
    for (arm,plate), rows in frame.groupby(cols[:2]):
        by_well = rows.groupby(['ImageNumber','well']).relative.mean().groupby('ImageNumber').mean()
        all_fields = rows.groupby('ImageNumber').relative.mean()
        if list(by_well.index)!=list(range(1,50)) or not np.isclose(all_fields.iloc[-1],measured[arm,plate],rtol=1e-10):
            raise ValueError('Incomplete plate trajectory or mismatch with published cell counts')
        trajectory.setdefault(arm,{})[plate] = dict(relative_by_well=by_well.tolist(),relative_by_field=all_fields.tolist(),
                                                     wells=rows.well.nunique(),fields=rows.Metadata_Field.nunique())
    if len(trajectory.get('EGF',{}))!=3 or set(trajectory['EGF'])!=set(trajectory.get('PBS',{})):
        raise ValueError('Expected three matched plates')
    return trajectory


def simulate(trajectory, forecast, *, turnover='current'):
    model,identity = build_research_profile(background(),'flat90',ROOT/'results')
    if turnover != 'current':
        model = apply_myc_protein_kinetics_sbml(model,turnover)
    rhs = ConcentrationRHS(model, dict.fromkeys(LIGANDS,0.))
    jac = BoundedSparseJacobian(rhs)
    before = preincubate(rhs,1080*60,rtol=1e-11,atol=1e-14)
    laws = audit_laws(model,{g:({**REACTIONS,**EXTRA_REACTIONS})[g] for g in GENES})
    xml = ET.fromstring(model)
    volumes = {e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    places = {e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    pools = protein_observers(read_observables(ROOT/'data/sparced/input_files/Observables.txt'),','.join(GENES),
                              rhs.species,places,volumes)
    masses = np.zeros((len(GENES),len(rhs.species)))
    for i,g in enumerate(GENES):
        for index,weight in pools[g]:
            masses[i,index] = weight
    rna = [rhs.species.index(laws[g]['mRNA']) for g in GENES]
    eif = rhs.species.index('EIF4E')
    kappa = np.array([laws[g]['kappa']*laws[g]['source_volume_L'] for g in GENES])
    km = np.array([laws[g]['Km'] for g in GENES])
    native, ratios, time_scales = {}, {}, {}
    plates = sorted(trajectory['EGF'])
    for arm,dose in [('EGF',1.56),('PBS',0.)]:
        start = add_ligand_bolus(rhs.species,before.y[:,-1],'E',dose)
        signal = solve_ivp(rhs,(0.,86400.),start,method='BDF',jac=jac,dense_output=True,rtol=1e-11,atol=1e-14)
        if not signal.success or signal.t[-1]!=86400.:
            raise ValueError('Incomplete signaling trajectory')
        stock = masses @ signal.y[:,-1]
        def replacement(hour):
            state = signal.sol(float(hour)*3600.)
            return 3600.*kappa*state[rna]*state[eif]/(km+state[eif])/(masses @ state)
        native[arm] = stock
        time_scales[arm] = dict(zip(GENES,(np.log(2.)/replacement(24.)*60).tolist()))
        ratios[arm] = {}
        for step in (2,6,24):
            hours = np.arange(0,25,step)
            counts = np.array([trajectory[arm][p]['relative_by_well'] for p in plates]).T[2*hours]
            growth = np.diff(np.log(counts),axis=0)/step
            both = np.column_stack([growth,np.maximum(growth,0.)])
            ratios[arm][step] = integrate_observer(replacement,hours,both)[-1]
    native_fold = native['EGF']/native['PBS']
    for g,e in forecast['hours']['24']['predictions']['flat90'].items():
        if turnover=='current' and not np.isclose(native_fold[GENES.index(g)],e,rtol=1e-6):
            raise ValueError('Native protein reconstruction disagrees with direct simulator')
    adjusted = {}
    for step in (2,6,24):
        fold = ratios['EGF'][step]/ratios['PBS'][step]*native_fold
        adjusted[step] = {label:{p:dict(zip(GENES,fold[i+offset].tolist())) for i,p in enumerate(plates)}
                          for label,offset in [('net_growth',0),('positive_growth_only',len(plates))]}
    return dict(parent_profile_sha256=identity['sbml_sha256'],profile_sha256=sha256(model.encode()).hexdigest(),
                MYC_kinetics=turnover, native_24h_fold=dict(zip(GENES,native_fold.tolist())),
                minutes_to_replace_ln2_of_stock_at_24h=time_scales, adjusted_24h_fold=adjusted)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('tracks','metrics','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    counts=relative_counts(args.tracks,args.metrics)
    forecast=(ROOT/'results/flat90_whole_protein_transfer.json').read_bytes()
    output=simulate(counts,json.loads(forecast))
    output['MCF10A_20min_balanced_sensitivity']=simulate(counts,json.loads(forecast),turnover='turnover_balanced')
    output.update(counts=counts,tracks_sha256=TRACKS_SHA,protein_forecast_receipt_sha256=sha256(forecast).hexdigest())
    with args.output.open('x') as stream:
        json.dump(output,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
