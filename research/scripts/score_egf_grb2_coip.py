"""Quantify the printed GRB2 and recovered EGFR in the registered MCF10A control lanes."""


def summarize_contrast(rows):
    if not rows:
        raise ValueError('Missing technical densitometry')
    folds = [r['fold'] for r in rows if r['fold'] is not None]
    lower = [r['lower_display'] for r in rows if r['lower_display'] is not None]
    return dict(n=len(rows), detectable=len(folds), fold_range=[min(folds),max(folds)] if len(folds)==len(rows) else None,
                minimum_display_lower=min(lower) if len(lower)==len(rows) else None)


def score(directory):
    from itertools import product
    from math import log2
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from forecast_egf_grb2_coip import SOURCES
    from score_flat90_transfer import RESULTS, read_json, require, save, sha
    from score_integrin_egf_blot import lane_signal, normalized_fold

    forecast_path = RESULTS/'egf_grb2_hartman_forecast.json.gz'
    seal = 'f5bad725340b563002bafb968e2bc9147fe6cea9344af78e929bfbe66f55dd69'
    require(sha(forecast_path)==seal and all(sha(directory/n)==d for n,d in SOURCES.items()), 'Unverified arm or source')
    forecast = read_json(forecast_path)
    with Image.open(directory/'nihms396874f2d.jpg') as original:
        require(original.size==(651,745), 'Different figure scale')
        image = np.asarray(original.convert('L'), dtype=np.float32)
    # Separate film strips have slightly different lane centers. The loading strip includes the full EGFR band.
    boxes = {'bound': ([140,178,222], (137,159), (126,135), (162,174)),
             'recovered': ([140,183,225], (574,613), (564,571), (617,624))}
    records = []
    for w,dy,dx,background in product((11,13,15), (-2,0,2), (-1,0,1), ('vertical','lateral')):
        layers = {}
        for name,(lanes,(t,b),above,below) in boxes.items():
            signals = []
            for x in lanes:
                cx = x+dx
                if background=='vertical':
                    signals.append(lane_signal(image, cx-w, cx+w, t+dy, b+dy, above, below))
                else:
                    # Transposition computes a local row-wise offset from the two narrow inter-lane strips.
                    signals.append(lane_signal(image.T,t+dy,b+dy,cx-w,cx+w,(x-20,x-17),(x+17,x+20)))
            layers[name] = signals
        contrasts = {}
        for key,i,j in [('ratio_2_over_0', 1,0), ('ratio_5_over_0',2,0), ('ratio_5_over_2',2,1)]:
            a,b = layers['bound'][i],layers['bound'][j]
            u,v = layers['recovered'][i],layers['recovered'][j]
            fold = normalized_fold(b,a,v,u)
            lower = (a['lower']*v['lower']/(b['upper']*u['upper'])
                     if b['upper']>0 and u['upper']>0 and v['detected'] and a['detected'] else None)
            contrasts[key] = dict(fold=fold, lower_display=lower)
        records.append(dict(halfwidth=w,dy=dy,dx=dx,background=background,layers=layers,contrasts=contrasts))
    central = next(r for r in records if (r['halfwidth'],r['dy'],r['dx'],r['background'])==(13,0,0,'vertical'))
    summary = {key:summarize_contrast([r['contrasts'][key] for r in records]) for key in central['contrasts']}
    performance = {}
    for key, metrics in summary.items():
        measured = central['contrasts'][key]['fold'] if metrics['fold_range'] else None
        performance[key] = {}
        for name, runs in forecast['arms'].items():
            ratios = {}
            for preparation, run in runs.items():
                p = run[key]
                # Stimulation folds from a sub-molecular modeled baseline are retained but unsuitable for log-error ranking.
                eligible = measured is not None and p is not None and (key=='ratio_5_over_2' or run['basal_bound_molecules']>=1)
                ratios[preparation] = dict(predicted=p, absolute_error_log2=abs(log2(p/measured)) if eligible else None)
            performance[key][name] = ratios
    output = RESULTS/'egf_grb2_hartman_independent_score.json.gz'
    save(output, dict(forecast_sha256=seal, sources=SOURCES, scorer_sha256=sha(Path(__file__)), registers=records,
                      summary=summary, primary_display=central['contrasts'], profile_errors=performance))
    return sha(output)


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    print(score(parser.parse_args().directory))
