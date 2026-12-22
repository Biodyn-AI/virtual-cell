"""Read both independent surface-receptor measurements and reconcile the simulated lipid/AKT history."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from scipy.io import loadmat
from audit_lyashenko_figure import recover_curve
from forecast_met_receptor_adaptation import ARMS,BACKGROUNDS,FIGURE_DOSES,SHOTS,SOURCE_MAT
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_lyashenko_hgf import compare_shape
from seal_met_adaptation_assays import SEAL,certificate

CENTERS={'HGF':[77,143,209,276,342],'E':[474,528,581,635,688,742]}
ZERO=270
UNIT=192


def figure_points(path):
    with Image.open(path) as im:
        pixels=np.array(im.convert('RGB').resize((763,329),Image.Resampling.LANCZOS))
    out={}
    for ligand,centers in CENTERS.items():
        out[ligand]={}
        for gene,colour in [('EGFR','E'),('MET','HGF')]:
            # The existing reader returns geometry in pixels and heights on the Figure 6 scale.
            # The antibody supplement has its own ordinate. Transform both the means and bounds.
            z=recover_curve(pixels,ligand,colour,centers)
            out[ligand][gene]=[dict(mean=(ZERO-p['pixel_y'])/UNIT,low=(ZERO-255+203*p['low'])/UNIT,
                                    high=(ZERO-255+203*p['high'])/UNIT,pixel_y=p['pixel_y'],
                                    adjacent_disagreement_px=p['adjacent_line_disagreement_px'],
                                    graphical_sd=p['supplied_graphical_sd']*203/UNIT if p['supplied_graphical_sd'] else None)
                               for p in z]
    return out


def compare_receptors(forecast,points,projection):
    curves={}
    for ligand,doses in FIGURE_DOSES.items():
        curves[ligand]={}
        for target in ('MET','EGFR'):
            observed=[r['mean'] for r in points[ligand][target]]
            values=[forecast['modelled_pools_nmol'][ligand][str(d)][target+'_'+projection][-1] for d in doses]
            curves[ligand][target]=compare_shape(observed,values)
    cognate=[curves['HGF']['MET'],curves['E']['EGFR']]
    return dict(curves=curves,cognate_mean_mae=mean(r['mae'] for r in cognate),cognate_flat_mae=mean(r['flat_mae'] for r in cognate))


def timecourse(forecast,source):
    assay=loadmat(source);doses=assay['doses'].ravel().tolist()
    require(doses==forecast['source_mat_doses'],'Different MAT dose ordering')
    curves={}
    for j,time in enumerate((150,180),1):
        obs=assay['segfr_150mins_avg' if time==150 else 'segfr_180mins'].ravel().tolist()
        sd=assay[f'segfr_{time}mins_sigma'].ravel().tolist()
        require(len(obs)==len(sd)==len(doses) and min(obs)>0 and min(sd)>=0,'Missing or invalid fluorescence reference')
        scores={}
        for k in ('surface','total','free'):
            values=[forecast['modelled_pools_nmol']['E'][str(dose)]['EGFR_'+k][j] for dose in doses]
            scores[k]=compare_shape(obs,values)
        curves[str(time)]=dict(fluorescence=obs,provided_sd=sd,comparisons=scores)
    return dict(doses_ng_ml=doses,clocks=curves)


def trace(forecast):
    traces={}
    for ligand,levels in BACKGROUNDS.items():
        record={}
        for d in levels:
            base=forecast['modelled_pools_nmol'][ligand][str(d)]
            instant=forecast['homologous_switch_nmol'][ligand][str(d)]
            after=instant[str(SHOTS[ligand])];sham=instant['0.0']
            receptor='MET' if ligand=='HGF' else 'EGFR'
            record[str(d)]=dict(surface_remaining=base[receptor+'_surface'][-1]/base[receptor+'_surface'][0],
                                internal_fraction=base[receptor+'_internal'][-1]/base[receptor+'_total'][-1],
                                free_fraction=base[receptor+'_free'][-1]/base[receptor+'_total'][-1],
                                pretreated_nmol={q:v[-1] for q,v in base.items()},
                                stimulus_minus_diluted_mock_nmol={q:after[q]-sham[q] for q in after})
        low,high=[record[str(d)] for d in (levels[0],levels[-1])]
        ratio={}
        for k,v in low['stimulus_minus_diluted_mock_nmol'].items():
            ratio[k]=high['stimulus_minus_diluted_mock_nmol'][k]/v if v else None
        traces[ligand]=dict(by_dose=record,high_to_low_induced_amount=ratio)
    return traces


def score(source,digest):
    require(sha(SEAL)==digest and certificate(source)==read_json(SEAL),'Different premeasured forecast')
    high=figure_points(source/'surface-publisher-hires.jpg');original=figure_points(source/'surface-supplement.jpg')
    scores={}
    for arm in ARMS:
        doc=read_json(RESULTS/f'met_adaptation_surface_{arm}_forecast.json.gz')
        scores[arm]=dict(receptors={q:compare_receptors(doc,high,q) for q in ('surface','free','total')},
                         original_image_surface=compare_receptors(doc,original,'surface'),
                         deposited_EGFR=timecourse(doc,source/SOURCE_MAT),mechanistic_trace=trace(doc))
    return dict(source_points=high,original_points=original,scores=scores,seal_sha256=digest,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path);parser.add_argument('--seal-sha',required=True)
    args=parser.parse_args();p=RESULTS/'met_adaptation_surface_transfer.json.gz';save(p,score(args.source,args.seal_sha));print(sha(p))
