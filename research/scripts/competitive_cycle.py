"""Run the published Heldt cell cycle and compare early-size forecasts with native RB and donor clocks."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from hms48_source import digest
from lineage_clock import load,save
from phase_clock_transfer import chao_cycles,liu_cycles
from size_division_transfer import liu_reference


HASHES={'competitive_cycle_heldt.xml':'56ada2bc9084381c5137ffb84c7607fdad3bf759fd4857a72f2ea4a4d91865f0',
        'curation_image.png':'929e1b168f4b2b68d0f578387363cc5409a7407f8373129210a66f42947cfb65',
        'figure1.sedml':'db723088cc293f2908d0be5c6ce80ab1613679e398f05f4e6bbf42edd6802920',
        'chao-fig1.xlsx':'d9dbacf954acd94593ad8a4fb4d5d00eba7634fab43d243f6a20c9e02b3f9081',
        'liu-fig3.mat':'4ef132c3a25cf25d1c119b2bba099279fa0f8275b76b9ac8d00d6714b515bd81',
        'rb_inheritance_native.json.gz':'46d7864bea489f5b4b5700ed050f56bab180745fdd3c1d26569c76880ed632a6',
        'ginzberg-fig4.zip':'614c64f0fa95bd444e13f2fbd5455176738cac6fffe4f7e52934850936556a37'}
MODEL_COLS=['time','Dna','aRc','tCa','tCe','tP21','tRb']


def checked(folder,name):
    path=folder/name
    if digest(path)!=HASHES[name]:
        raise ValueError(f'Unexpected source {name}')
    return path


def crossing(times, signal, level):
    times,signal=np.asarray(times),np.asarray(signal)
    passed=np.flatnonzero(signal>=level)
    if not len(passed):
        raise ValueError(f'Trajectory never crosses {level}')
    hi=passed[0]
    if hi==0:
        return float(times[0])
    return float(np.interp(level,signal[hi-1:hi+1],times[hi-1:hi+1]))


def interpolate_crossings(ages,curves,threshold):
    return np.array([crossing(ages,c,threshold) for c in curves])


def shape_clock(x,shape,observed):
    # A nonnegative gain preserves the model's sign. The endpoint intercept is a robust donor median.
    order=np.argsort(x)
    shape,observed=np.asarray(shape),np.asarray(observed)
    center=np.interp(0.,np.array(x)[order],shape[order])
    dif=shape-center
    denom=np.sum((dif-dif.mean())**2)
    gain=max(0.,np.dot(dif-dif.mean(),observed-observed.mean())/denom) if denom>1e-12 else 0.
    return float(np.median(observed-gain*dif)),float(gain)


def simulate_heldt(model,size=1.,tolerance=1e-8):
    model.resetAll()
    model.integrator.relative_tolerance=tolerance
    model.integrator.absolute_tolerance=1e-12
    model['[pRb]']=5./size
    return np.asarray(model.simulate(0,1800,1801,MODEL_COLS))


def curation(raw,trace):
    # Axis calibration and curve colors from the archived BioModels Figure 1Bi.
    img=np.asarray(Image.open(checked(raw,'curation_image.png')).convert('RGB'),dtype=int)
    red,green,blue=img[:,:,0],img[:,:,1],img[:,:,2]
    masks={'tCa':(red>220)&(green<75)&(blue<75),'tCe':(blue>220)&(red<75)&(green<75),
           'tP21':(green>155)&(red<75)&(blue<75),'aRc':(blue>210)&(green>125)&(red<75)}
    out={}
    for name,mask in masks.items():
        errs=[]
        # Skip borders, overlapping origin, and the steep initial vertical segment.
        for col in range(70,623,2):
            pix=np.flatnonzero(mask[35:365,col])+35
            if len(pix) and max(pix)-min(pix)<5:
                actual=(364.-np.median(pix))/(330.5/1.6)
                predicted=np.interp((col-63)*1200./560.,trace[:,0],trace[:,MODEL_COLS.index(name)])
                errs.append(abs(actual-predicted))
        if len(errs)<160 or np.mean(errs)>.025:
            raise ValueError(f'Curation mismatch in {name}: {len(errs)}, {np.mean(errs)}')
        out[name]={'n_pixels':len(errs),'mae':float(np.mean(errs)),'p95':float(np.quantile(errs,.95))}
    return out


def freeze(raw,refs):
    import roadrunner
    source=checked(raw,'competitive_cycle_heldt.xml')
    checked(raw,'figure1.sedml')
    rr=roadrunner.RoadRunner(str(source))
    reference=simulate_heldt(rr)
    tight=simulate_heldt(rr,tolerance=1e-10)
    held_grid=np.geomspace(.50,2.,81)
    held_g1=[]
    held_censored=[]
    for size in held_grid:
        curve=simulate_heldt(rr,size)
        entered=bool(np.any(curve[:,1]>=.01))
        held_censored.append(not entered)
        held_g1.append(crossing(curve[:,0],curve[:,1],.01)/60 if entered else 30.)
    thresholds={str(frac):crossing(reference[:,0],reference[:,1],frac)/60 for frac in (.005,.01,.02,.98,.99,.995)}
    native=load(checked(refs,'rb_inheritance_native.json.gz'))
    ages=np.asarray(native['age_hours'])
    rb_ratio=np.asarray(native['mother_total_rb'])/native['mother_total_rb'][native['mother_hours'].index(20.)]
    level0=np.argmin(abs(rb_ratio-1.))
    phospho=np.asarray(native['hyperphosphorylated_rb'])
    frac=phospho/(phospho+np.asarray(native['active_rb']))
    donor_path=checked(raw,'liu-fig3.mat')
    lines={}
    for line in ('RPE','HeLa'):
        rows=liu_reference(donor_path,line)
        rank,g1,division,mass=rows.T
        cutoff=np.interp(np.median(g1),ages,frac[level0])
        # A newborn with relative size s receives reference concentration / s. Clip only to the simulated grid.
        native_g1=interpolate_crossings(ages,frac,cutoff)
        clocks={}
        curves={'heldt':(held_grid,np.array(held_g1)),'native':((1./rb_ratio)[::-1],native_g1[::-1])}
        for label,(grid,values) in curves.items():
            shape=np.interp(mass,grid,values)
            intercept,gain=shape_clock(np.log(mass),shape,g1)
            clocks[label]={'size_grid':grid.tolist(),'g1_hours':values.tolist(),'intercept':intercept,
                'gain':gain,'ref':float(np.interp(1.,grid,values)),
                'outside_donor':float(np.mean((mass<min(grid))|(mass>max(grid))))}
        lines[line]={'rank':rank.tolist(),'g1':g1.tolist(),'division':division.tolist(),'relative_mass':mass.tolist(),
            'median_post_g1':float(np.median(division-g1)),'readout':float(cutoff),'clocks':clocks}
    cohorts={'Chao_RPE':chao_cycles(checked(raw,'chao-fig1.xlsx')),
             **{'Liu_'+line:stages for line,_,stages,_ in liu_cycles(donor_path)}}
    age_g1=thresholds['0.01']
    duration=thresholds['0.99']-age_g1
    validations={key:{'n':len(v),'median_g1':float(np.median(v[:,0])),'median_s':float(np.median(v[:,1])),
                'g1_mae':float(np.mean(abs(v[:,0]-age_g1))), 's_mae':float(np.mean(abs(v[:,1]-duration)))} for key,v in cohorts.items()}
    return {'model_sha256':HASHES[source.name],'input_sha256':{k:v for k,v in HASHES.items() if 'ginzberg' not in k},
            'reference':{'curation':curation(raw,reference),'transitions_hours':thresholds,
                         'max_solver_difference':float(np.max(abs(reference[:1201]-tight[:1201]))),
                         'data':reference[::12].tolist(),'columns':MODEL_COLS,'held_complete_cycles':validations},
            'heldt_censored_sizes':held_grid[held_censored].tolist(),'lines':lines}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('raw','reference','output'):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    save(a.output,freeze(a.raw,a.reference))
