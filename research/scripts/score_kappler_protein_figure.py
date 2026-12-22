"""Read the MCF10A+EGF RPPA protein curves from Kappler et al. Figure 4."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
FIGURE_SHA='dc5485fb2ce6f5580b80e155cdf8cc3b40ccfd512dfd06afe318bf00f1b37d4d'
FORECAST_SHA='13f0f5ebee752b177eeea2e1430836ae1f9b60d1df19758334adb06ed7444bd7'
CLOCK=[0,30,60,90,120,150]
# Published native JPEG coordinates. Each endpoint has its own labeled linear ordinate.
PANELS={
    'EGFR_pY1068':([155.3,232.7,309.7,387.0,464.4,541.2],(575.5,820.),.30,0.),
    'MYC':([142.4,221.9,301.7,381.1,460.9,540.3],(86.5,330.5),1.20,0.),
    'ppERK':([1343.5,1421.1,1497.8,1575.3,1652.5,1729.7],(1066.,1310.5),.16,.06),
}


def extract_trace(mask,xs,axis,high,low):
    # The colored line connects the reported central values. Fit its interior
    # segments, reserving the knots for the separately plotted replicate markers.
    top,bottom=axis
    endpoints=[[] for _ in xs]
    segment_fit=[]
    for i,(start,end) in enumerate(zip(xs,xs[1:])):
        columns,ordinates=[],[]
        for column in range(int(np.ceil(start+6)),int(np.floor(end-6))+1):
            y=np.flatnonzero(mask[int(top)-1:int(bottom)+2,column])+int(top)-1 if top>=1 else np.flatnonzero(mask[:int(bottom)+2,column])
            if len(y):
                columns.append(column)
                ordinates.append(np.median(y))
        if len(columns)<max(8,.65*(end-start-12)):
            raise ValueError('Insufficient colored pixels in line segment')
        coeff=np.polyfit(columns,ordinates,1)
        residual=np.abs(np.polyval(coeff,columns)-ordinates)
        if np.median(residual)>1.1 or np.quantile(residual,.95)>2.:
            raise ValueError('Trace deviates from its line segment')
        endpoints[i].append(float(np.polyval(coeff,start)))
        endpoints[i+1].append(float(np.polyval(coeff,end)))
        segment_fit.append(dict(used_columns=len(columns),median_residual_px=float(np.median(residual)),p95_residual_px=float(np.quantile(residual,.95))))
    centers=np.array([np.mean(p) for p in endpoints])
    def value(y):
        return high+(np.asarray(y)-top)*(low-high)/(bottom-top)
    levels=value(centers)
    if min(levels)<=0:
        raise ValueError('Cannot score a nonpositive normalized fold')
    ink,central=[],[]
    lo,hi=max(0,int(top)-1),int(bottom)+2
    for x,points in zip(xs,endpoints):
        visible=np.where(mask[lo:hi,round(x)-2:round(x)+3])[0]+lo
        if not len(visible) or max(points)-min(points)>3:
            raise ValueError('Missing or mismatched sample knot')
        central.append([float(value(max(points)+1.5)),float(value(min(points)-1.5))])
        ink.append([float(value(max(max(visible),max(points))+1)),float(value(min(min(visible),min(points))-1))])
    def ratios(intervals):
        return [[1.,1.]]+[[max(0.,a/intervals[0][1]),b/intervals[0][0]] for a,b in intervals[1:]]
    return dict(center_pixel_y=centers.tolist(),relative_concentration=levels.tolist(),own_T0_fold=(levels/levels[0]).tolist(),
                segment_fit=segment_fit,central_digitization_fold_range=ratios(central),visible_ordinate_fold_range=ratios(ink),
                visible_ordinate_concentration_range=ink)


def compare_folds(predicted,observation,extinguished_receptor=False):
    measured=np.asarray(observation['own_T0_fold'])
    model=np.asarray(predicted)
    if model.shape!=measured.shape or not np.isclose(model[0],1,rtol=0.,atol=2e-12) or measured[0]!=1 or not np.isfinite(model).all():
        raise ValueError('Expected positive paired folds with an own-T0 reference')
    if min(model)<=0:
        if not extinguished_receptor or min(model)<-1e-12:
            raise ValueError('Unexpected nonpositive model fold')
        return dict(model_fold=model.tolist(),mae_log2=None,nonpositive_post_indices=np.flatnonzero(model<=0).tolist(),
                    mae_linear_fold=float(abs(model[1:]-measured[1:]).mean()),n_post=len(model)-1,
                    status='nonpositive near-zero receptor state under complete inhibition prevents a finite full-window log error')
    pred,obs=np.log2(model[1:]),np.log2(measured[1:])
    central=np.log2(np.asarray(observation['central_digitization_fold_range'])[1:])
    visible=np.asarray(observation['visible_ordinate_fold_range'])[1:]
    errors=abs(pred-obs)
    low=np.maximum(0,np.maximum(central[:,0]-pred,pred-central[:,1]))
    high=np.maximum(abs(central[:,0]-pred),abs(central[:,1]-pred))
    return dict(model_fold=model.tolist(),absolute_log2_error=errors.tolist(),mae_log2=float(errors.mean()),
                mae_central_digitization_range=[float(low.mean()),float(high.mean())],
                correct_direction=int((obs*pred>0).sum()),n_post=len(obs),
                inside_visible_range=int(((model[1:]>=visible[:,0])&(model[1:]<=visible[:,1])).sum()))


def model_comparisons(series):
    import gzip
    path=ROOT/'results/egfr_kinase_block_gse23135_forecast.json.gz'
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=FORECAST_SHA:
        raise ValueError('Changed pre-extraction model forecast')
    forecast=json.loads(gzip.decompress(raw))
    indices=[forecast['minutes'].index(t) for t in CLOCK]
    matches={'MYC':['MYC'],'ppERK':['ppERK'],'EGFR_pY1068':['surface_pEGFR_dimers','internal_pEGFR_dimers']}
    report={}
    for assay,observable_names in matches.items():
        observation=series[assay]
        scores={'constant':compare_folds([1.]*len(CLOCK),observation)}
        for cohort,record in forecast['runs'].items():
            if record['minutes']!=forecast['minutes']:
                raise ValueError('Inconsistent treatment clocks')
            scores[cohort]={}
            for arm,scenario in record['arms'].items():
                scores[cohort][arm]={}
                for name in observable_names:
                    prediction=[scenario['protein_folds'][name][i] for i in indices]
                    scores[cohort][arm][name]=compare_folds(prediction,observation,
                        extinguished_receptor=arm=='complete' and assay=='EGFR_pY1068')
        report[assay]=scores
    return report


def main():
    from PIL import Image
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('figure',type=Path)
    cli.add_argument('--pEGFR-only',action='store_true')
    args=cli.parse_args()
    if sha256(args.figure.read_bytes()).hexdigest()!=FIGURE_SHA:
        raise ValueError('Expected the PDF-embedded Figure 4 native raster')
    pixels=np.array(Image.open(args.figure).convert('RGB'),dtype=np.int16)
    if pixels.shape!=(1890,1772,3):
        raise ValueError('Incorrect chart geometry')
    red,green,blue=pixels.transpose(2,0,1)
    selected=['EGFR_pY1068'] if args.pEGFR_only else list(PANELS)
    records={}
    for label in selected:
        extrapolations={}
        for name,b_min,g_min in [('primary',55,16),('lower_saturation',40,12),('higher_saturation',70,20)]:
            blue_trace=(blue-red>b_min)&(blue-green>g_min)&(green-red>12)
            extrapolations[name]=extract_trace(blue_trace,*PANELS[label])
        predicted=np.array(extrapolations['primary']['own_T0_fold'])
        differences=[max(abs(predicted-np.asarray(v['own_T0_fold']))) for v in extrapolations.values()]
        records[label]=dict(**extrapolations['primary'],max_abs_threshold_change=float(max(differences)),
                            axis_xy=PANELS[label],threshold_fold={k:v['own_T0_fold'] for k,v in extrapolations.items()})
    report=dict(study='Kappler et al. 2015',figure='Figure 4',figure_sha256=FIGURE_SHA,forecast_sha256=FORECAST_SHA,
                minutes=CLOCK,cell='MCF10A + EGF',gefitinib_uM=.5,reference='own T0',replicates=2,
                series=records,ordinate='loading-normalized linear RPPA relative concentration; matched blue trace')
    dest=ROOT/'results'/('kappler_gefitinib_pEGFR.json' if args.pEGFR_only else 'kappler_gefitinib_protein_observations.json')
    payload=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if dest.exists() and dest.read_bytes()!=payload:
        raise ValueError('A different chart readback already exists')
    dest.write_bytes(payload)
    if not args.pEGFR_only:
        score=ROOT/'results/kappler_gefitinib_protein_score.json'
        review=dict(minutes=CLOCK,figure_sha256=FIGURE_SHA,forecast_sha256=FORECAST_SHA,
                    observed_sha256=sha256(payload).hexdigest(),scores=model_comparisons(records))
        assessed=(json.dumps(review,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        if score.exists() and score.read_bytes()!=assessed:
            raise ValueError('A different protein evaluation already exists')
        score.write_bytes(assessed)


if __name__=='__main__':
    main()
