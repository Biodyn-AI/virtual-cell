"""Evaluate the frozen SOS exchange arms against measured FOS, IP3 and broad RNA."""

from math import isfinite, log2


def compare_clock(observed, forecast):
    from score_hgf_availability_transfer import compare

    if observed.keys() != forecast.keys() or 0 not in observed or len(observed) < 2:
        raise ValueError('Incomplete matched clock series')
    if any(not isfinite(v) for v in [*observed.values(), *forecast.values()]):
        raise ValueError('Nonfinite clock series')
    after_zero = {m: y for m, y in observed.items() if m > 0}
    summary = compare(after_zero, {m: forecast[m] for m in after_zero})
    for label, curve in [('observed', observed), ('predicted', forecast)]:
        highest = max(curve.values())
        summary[label + '_peak_minutes'] = sorted(m for m, y in curve.items() if abs(y-highest) <= 1e-12)
    return summary


def collateral_scores(forecast, archived):
    from score_egf_plc_ip3 import collateral
    from score_hgf_availability_transfer import compare

    variants, lipid = {}, {}
    for label, cohorts in forecast['arms'].items():
        gross = cohorts['Gross']
        variants[label] = {'cohorts': {'18': {'minutes': gross['minutes'], 'by_EGF_ng_ml': {
            '10': {'ppERK': gross['pERK_nmol'], 'rna_log2_vs_vehicle': gross['rna_log2_vs_vehicle']},
            '0': {'ppERK': gross['vehicle_pERK_nmol']}}}}}
        ip = cohorts['IP3']
        by_minute = {str(float(m)): f for m, f in zip(ip['minutes'], ip['IP3_folds'], strict=True)}
        lipid[label] = {}
        for study, panels in archived['isotope'].items():
            measured = {m: log2(r['corrected_fold']) for m, r in panels.items() if r.get('corrected_fold')}
            lipid[label][study] = compare(measured, {m: log2(by_minute[m]) for m in measured})
    broad = collateral(variants)
    # Same 89-gene acquisition and matched vehicle comparisons as the original binary PLC ablation.
    replay = max(abs(broad['RNA'][h][new][group]['fitted_mae'] - archived['Gross']['RNA'][h][old][group]['fitted_mae'])
                 for h, arms in broad['RNA'].items() for new, old in [('native', 'native'), ('plc_off', 'withdrawn')]
                 for group in arms[new])
    if replay > 1e-5:
        raise ValueError(f'RNA baseline replay discrepancy {replay:g}')
    return {'Gross': broad, 'IP3': lipid, 'RNA_replay_max_log2_MAE_difference': replay}


def mean_line(ink, minutes, x_axis, y_axis, window, margin):
    """Fit each line segment away from its printed dots, then evaluate its two endpoints."""
    import numpy as np

    x0, dx = x_axis
    y0, dy = y_axis
    top, bottom = window
    sides = {m: [] for m in minutes}
    for left, right in zip(minutes, minutes[1:]):
        xs = np.arange(np.ceil(x0+dx*left+margin), np.floor(x0+dx*right-margin)+1, dtype=int)
        rows = [np.flatnonzero(ink[top:bottom, x]) + top for x in xs]
        if len(rows) < 3 or any(not r.size for r in rows):
            raise ValueError('Incomplete printed mean segment')
        slope, intercept = np.polyfit(xs, [np.median(r) for r in rows], 1)
        for m in (left, right):
            sides[m].append(float((slope * (x0+dx*m) + intercept - y0) / dy))
    return {'centers': {m: float(np.mean(v)) for m, v in sides.items()}, 'sides': sides}


def figure_readings(thesis):
    from hashlib import sha256
    from itertools import groupby
    import numpy as np
    from PIL import Image
    from pypdf import PdfReader
    from forecast_egf_sos_transfer import THESIS, FOS_MIN
    from score_flat90_transfer import require, sha

    require(sha(thesis) == THESIS, 'Changed RT-qPCR source')
    page = PdfReader(thesis).pages[84]
    image = page.images[0].image
    white = Image.new('RGBA', image.size, 'white')
    white.alpha_composite(image.convert('RGBA'))
    gray = np.asarray(white.convert('L'))
    digest = sha256(gray.tobytes()).hexdigest()
    require(gray.shape == (1748, 1234) and digest == '4cc31446659120b5a26216c41575cf95ca47704c34ffad3031e691f47eef9843',
            'Different FOS raster extraction')
    def ticks(values):
        groups = groupby(enumerate(values), lambda r: r[1])
        return np.array([np.mean([k for k, _ in points]) for dark, points in groups if dark])
    technical = {}
    for threshold in (75, 160, 220):
        ink = gray < threshold
        tx, ty = ticks(ink[449, 145:590]) + 145, ticks(ink[:448, 143])
        require(len(tx) == 7 and len(ty) == 10, 'Unresolved tick intervals')
        x_axis = np.polynomial.polynomial.polyfit(range(0, 361, 60), tx, 1)
        y_axis = np.polynomial.polynomial.polyfit(range(7, -3, -1), ty, 1)
        for margin in (5, 6):
            trace = mean_line(ink, FOS_MIN, x_axis, y_axis, (98, 425), margin)
            require(abs(trace['centers'][0]) < .055, 'Mean baseline conflicts with normalized fold of one')
            trace['centers'][0] = 0.
            technical[f'{threshold}_{margin}'] = dict(**trace, x_axis=x_axis.tolist(), y_axis=y_axis.tolist())
    # The three printed experiment symbols are clearly separable at each of these clocks.
    windows = {60: [(189,204), (220,241), (253,276)], 75: [(241,258), (292,317), (340,361)],
               90: [(289,309), (325,340), (342,360)]}
    primary = technical['160_5']
    y0, dy = primary['y_axis']
    replicates = {}
    for m, boxes in windows.items():
        x = round(primary['x_axis'][0]+primary['x_axis'][1]*m)
        y = [np.median(np.flatnonzero(gray[a:b, x] < 160)) + a for a, b in boxes]
        fold = ((np.asarray(y) - y0) / dy).tolist()
        require(abs(log2(np.mean(2**np.asarray(fold))) - primary['centers'][m]) < .05,
                'Replicate arithmetic-fold mean disagrees with drawn mean')
        replicates[m] = fold
    return dict(pixel_sha256=digest, technical=technical, primary=primary['centers'],
                independently_resolvable_triplicates_log2=replicates)


def score(thesis, seal):
    from itertools import product
    from pathlib import Path
    from statistics import mean
    from forecast_egf_sos_transfer import OUTPUT
    from score_flat90_transfer import RESULTS, read_json, require, sha

    require(seal == '4ddca8a6619200a7d7c397659173c1db7366158c79b97fb7246fbe8194e0dea0' and sha(OUTPUT) == seal,
            'Changed five-arm RNA forecast')
    forecast = read_json(OUTPUT)
    observed = figure_readings(thesis)
    baseline = {m: y for m, y in observed['primary'].items() if m != 360}
    groups = {}
    for cohort in ('Manchester_insulin', 'Manchester_without_insulin'):
        scores = {}
        curves = {'constant': {m: 0. for m in observed['primary']}}
        for arm, runs in forecast['arms'].items():
            curves[arm] = dict(zip(runs[cohort]['minutes'], runs[cohort]['FOS_log2_own_T0'], strict=True))
        for arm, curve in curves.items():
            pred = {m: curve[m] for m in baseline}
            scores[arm] = compare_clock(baseline, pred)
            scores[arm]['terminal_360_log2'] = dict(observed=observed['primary'][360], predicted=curve[360])
            technical = [compare_clock({m: s['centers'][m] for m in baseline}, pred)['fitted_mae']
                         for s in observed['technical'].values()]
            scores[arm]['technical_MAE_range'] = [min(technical), max(technical)]
            dots = observed['independently_resolvable_triplicates_log2']
            errors = []
            for omit in product(range(3), repeat=len(dots)):
                leave_one = {m: log2(mean(2**v for j, v in enumerate(dots[m]) if j != k))
                             for m, k in zip(dots, omit, strict=True)}
                errors.append(mean(abs(pred[m]-v) for m, v in leave_one.items()))
            scores[arm]['three_resolved_clocks_omit_one_range'] = [min(errors), max(errors)]
        groups[cohort] = scores
    previous = RESULTS/'egf_plc_ip3_calcium_rna_score.json.gz'
    return dict(five_arm_sha256=seal, qPCR=observed, Manchester=groups,
                **collateral_scores(forecast, read_json(previous)), source_sha256=sha(thesis),
                RNA_IP3_comparator_sha256=sha(previous), scorer_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from score_flat90_transfer import RESULTS, save, sha

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('thesis', type=Path)
    parser.add_argument('seal')
    args = parser.parse_args()
    output = RESULTS/'egf_sos_exchange_fos_ip3_rna_score.json.gz'
    save(output, score(args.thesis, args.seal))
    print(sha(output))
