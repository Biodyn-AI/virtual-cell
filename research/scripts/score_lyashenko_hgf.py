"""Score prospective cross-ligand pAKT curve shapes and deposited EGF-only measurements."""
import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image
from scipy.io import loadmat

from forecast_lyashenko_hgf import ARMS, BACKGROUNDS, FIRST_DOSES, FIRST_TIMES, PLAN, SHOTS
from score_flat90_transfer import RESULTS, read_json, require, save, sha

SOURCE_HASHES = {
    'elife-50342-fig6.jpg':'cfcb1a6ad6cdf3f7edf4da9d767482d8c66f1b60471a4dfe82b7950dd8b66b8b',
    'pakt_timecourses_first_step.mat':'dadfa3bd4c1c5fa9328a2a90f6f99bfae6ffd1c2d3b0a603da416b049d989e8e',
    'elife-50342-code1.zip':'2ff4a68d9919b9006b978b93ba1939b0fd3e4a1a61da50da44f1da8fb3c02745',
}
CENTERS = {'HGF':[83,147,212,275,339], 'E':[481,563,645,727]}
LEGEND = {'HGF':(71,228), 'E':(467,624)}
SEAL = RESULTS/'lyashenko_akt_independent_forecast_seal.json'


def read_point(frame, x, panel, stimulus):
    """Read the median coloured line at a dose. Exclude the coloured sample inside the legend."""
    r,g,b=np.moveaxis(frame.astype(np.int16),2,0)
    def center(threshold, half_width, offset):
        dominant = np.minimum(b-r,b-g) if stimulus=='E' else np.minimum(r-b,r-g)
        mask=dominant>threshold
        left,right=LEGEND[panel]
        mask[193:248,left:right+1]=False
        columns=[]
        for col in range(x+offset-half_width,x+offset+half_width+1):
            rows=np.flatnonzero(mask[31:255,col])+31
            if len(rows):
                columns.append(float(np.median(rows)))
        return (median(columns),len(columns)) if columns else (None,0)
    y,n=center(40,2,0)
    heights=[(255-row)/203 for t in (25,40,65) for w in (2,4) for d in (-2,0,2)
             if (row:=center(t,w,d)[0]) is not None]
    return dict(mean=(255-y)/203 if y is not None else None, pixel_y=y, columns=n,
                low=min(heights,default=None), high=max(heights,default=None))


def compare_shape(observed, predicted):
    require(len(observed)==len(predicted)>1,'Mismatched shape')
    if observed[0] is None or observed[0]<=0 or predicted[0]<=0:
        return dict(mae=None,reason='unusable low-reference measurement or model value')
    indices=[i for i in range(1,len(observed)) if observed[i] is not None]
    o=[None if v is None else v/observed[0] for v in observed]
    p=[v/predicted[0] for v in predicted]
    pairs=list(combinations([0,*indices],2))
    ordered=[(i,j) for i,j in pairs if o[i]!=o[j]]
    concordant=sum((p[j]-p[i])*(o[j]-o[i])>0 for i,j in ordered)
    return dict(indices=indices,observed=o,predicted=p,
                mae=mean(abs(p[i]-o[i]) for i in indices) if indices else None,
                flat_mae=mean(abs(1-o[i]) for i in indices) if indices else None,
                sign_pairs=[concordant,len(ordered)],last_ratio=o[-1])


def molecular_amount(pools, inclusive):
    return np.asarray(pools['known_S473_AKT'])+inclusive*np.asarray(pools['undetermined_mono_AKT'])


def forecasts():
    return {arm:RESULTS/f'lyashenko_akt_{arm}.json.gz' for arm in ARMS}


def register(source):
    for filename,digest in SOURCE_HASHES.items():
        require(sha(source/filename)==digest,'Study source digest changed')
    fit=RESULTS/'met_plc_gross_calibration.json.gz'; input_fit=RESULTS/'hgf_erk_availability_fit.json.gz'
    expected_xml={'met_plc':read_json(fit)['sbml_sha256'],
                  'nominal':read_json(input_fit)['sbml_sha256'],'reduced_input':read_json(input_fit)['sbml_sha256']}
    forecaster=Path(__file__).with_name('forecast_lyashenko_hgf.py')
    for arm,path in forecasts().items():
        cell=read_json(path)
        require((cell['arm'],cell['sbml_sha256'],cell['protocol_sha256'],cell['forecaster_sha256'])==
                (arm,expected_xml[arm],sha(PLAN),sha(forecaster)), 'Forecast provenance changed')
        require(cell['donor_HGF_fit_sha256']==sha(input_fit) and cell['donor_MET_PLC_fit_sha256']==sha(fit),
                'Donor calibration changed')
        require(cell['first_step_min']==FIRST_TIMES and cell['first_step_EGF_ng_ml']==FIRST_DOSES and
                cell['background_min']==180 and cell['second_exposure_min']==10 and cell['wash_hours']==20,
                'Protocol clocks changed')
        for ligand,levels in BACKGROUNDS.items():
            for level in levels:
                readings=cell['conditions'][ligand][str(level)]['stimulus_nmol']
                for shot in SHOTS:
                    for retained in (.5,.75,1.):
                        for meaning in (('added','final') if shot==ligand else ('added',)):
                            pools=readings[shot][f'{retained}_{meaning}']
                            require(0<molecular_amount(pools,0)<=molecular_amount(pools,1)<=pools['total_AKT'],
                                    'Invalid forecast occupancy')
        for dose in FIRST_DOSES:
            pool=cell['first_step_nmol'][str(dose)]
            require(len(pool['total_AKT'])==len(FIRST_TIMES) and np.all(molecular_amount(pool,0)>0),
                    'Invalid first-step model output')
    return dict(source_sha256=SOURCE_HASHES,models_sha256=expected_xml,protocol_sha256=sha(PLAN),
                scorer_sha256=sha(Path(__file__)),forecaster_sha256=sha(forecaster),
                forecast_sha256={a:sha(p) for a,p in forecasts().items()},
                dose_axis_pixels=CENTERS,zero_y=255,one_y=52,first_step_10min_anchor_ng_ml=10**.5,
                technical_wells=3,shape_sensitivity='Reread each dose with 18 colour threshold and window combinations')


def compare_switch(cell, points, retained, inclusive, meaning):
    rows={}
    zero=float(molecular_amount(cell['unstimulated_at_190_nmol'],inclusive))
    for ligand,levels in BACKGROUNDS.items():
        rows[ligand]={}
        for shot in SHOTS:
            convention=meaning if shot==ligand else 'added'
            forecast=[float(molecular_amount(cell['conditions'][ligand][str(d)]['stimulus_nmol'][shot]
                                              [f'{retained}_{convention}'],inclusive))-zero for d in levels]
            measured=[point['mean'] for point in points[ligand][shot]]
            rows[ligand][shot]={**compare_shape(measured,forecast),'forecast_excess_nmol':forecast}
    hetero=[rows['HGF']['E'],rows['E']['HGF']]
    complete=all(r['mae'] is not None for r in hetero)
    return dict(curves=rows,heterologous_mae=mean(r['mae'] for r in hetero) if complete else None,
                flat_mae=mean(r['flat_mae'] for r in hetero) if complete else None)


def first_step(cell, assay):
    # Fixed 3.16 ng/mL reference is present in the deposited EGF calibration. Ignore the
    # zero clock and 10-minute normalization point when scoring the six other clocks.
    require(np.allclose(assay['time'].ravel(),FIRST_TIMES) and np.allclose(assay['doses'].ravel(),FIRST_DOSES),
            'Author assay coordinates disagree')
    observed=np.asarray(assay['pAkt'],float); sd=np.asarray(assay['pAkt_sigmas'],float)
    require(observed.shape==sd.shape==(10,8) and np.all(np.isfinite(observed)) and np.all(sd>=0),'Malformed EGF matrix')
    corrected=observed-observed[0]
    pred=np.array([molecular_amount(cell['first_step_nmol'][str(d)],0) for d in FIRST_DOSES])
    pred=pred-pred[0]
    i=FIRST_TIMES.index(10); d=FIRST_DOSES.index(10**.5)
    order=[d,*[j for j in range(1,len(FIRST_DOSES)) if j!=d]]
    dose_curve=compare_shape(corrected[order,i].tolist(),pred[order,i].tolist())
    clocks=[i,*[j for j,t in enumerate(FIRST_TIMES) if t not in (0,10)]]
    rows={str(FIRST_DOSES[j]):compare_shape(corrected[j,clocks].tolist(),pred[j,clocks].tolist()) for j in range(1,10)}
    valid=[r for r in rows.values() if r['mae'] is not None]
    return dict(measured=observed.tolist(),supplied_sd=sd.tolist(),matched_zero_subtracted=corrected.tolist(),
                modeled_excess_nmol=pred.tolist(),dose_order=[FIRST_DOSES[j] for j in order],dose_curve_10min=dose_curve,
                clock_order=[FIRST_TIMES[j] for j in clocks],temporal_by_dose=rows,
                mean_temporal_mae=mean(r['mae'] for r in valid) if valid else None,
                valid_temporal_doses=len(valid))


def score(source, expected):
    require(sha(SEAL)==expected and read_json(SEAL)==register(source),'Source/forecast/scorer differs from seal')
    pixels=np.array(Image.open(source/'elife-50342-fig6.jpg').convert('RGB'))
    require(pixels.shape==(591,760,3),'Unexpected study image size')
    points={bg:{shot:[read_point(pixels,x,bg,shot) for x in centers] for shot in SHOTS}
            for bg,centers in CENTERS.items()}
    assay=loadmat(source/'pakt_timecourses_first_step.mat')
    comparisons={};controls={}
    for arm,path in forecasts().items():
        cell=read_json(path)
        comparisons[arm]={f'{retain}_{scope}_{meaning}':compare_switch(cell,points,retain,inclusive,meaning)
                          for retain in (.5,.75,1.) for scope,inclusive in [('certain',0),('inclusive',1)]
                          for meaning in ('added','final')}
        controls[arm]=first_step(cell,assay)
    return dict(seal_sha256=expected,figure_points=points,comparisons=comparisons,EGF_first_step=controls)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','score'));cli.add_argument('source',type=Path);cli.add_argument('--seal-sha')
    args=cli.parse_args()
    if args.mode=='register':
        save(SEAL,register(args.source));print(sha(SEAL))
    else:
        output=RESULTS/'lyashenko_akt_independent_transfer.json.gz'
        save(output,score(args.source,args.seal_sha));print(sha(output))
