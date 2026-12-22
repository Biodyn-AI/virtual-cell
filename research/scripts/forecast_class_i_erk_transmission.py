"""Calibrate a class-I-sensitive ERK response to A66 and predict a separate alpelisib blot."""
import argparse
from math import isfinite, log
from pathlib import Path

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha

PLAN = ROOT / 'docs/CLASS_I_ERK_TRANSMISSION_PLAN.md'
A66 = RESULTS / 'class_i_pi3k_a66_lipid_fit.json.gz'
BYL = RESULTS / 'alpelisib_class_i_lipid_fit.json.gz'
BLOT = RESULTS / 'class_i_a66_phosphosignal_transfer.json.gz'


def transfer_exponent(anchor, measured):
    require(0 < anchor < 1 and 0 <= measured <= 1, 'Invalid calibration activities')
    # A fully suppressed donor gives the infinite-exponent limit for every subvehicle activity.
    return None if measured == 0 else log(measured) / log(anchor)


def effective_residual(activity, exponent):
    require(0 <= activity <= 1 and (exponent is None or (isfinite(exponent) and exponent >= 0)),
            'Invalid class I activity or transmission exponent')
    if exponent is None:
        return float(activity == 1.)
    return activity ** exponent


def forecast_transfer(grade, donor_fit=None):
    import libsbml
    from scipy.optimize import brentq
    from fit_erk_rna_response import background
    from forecast_benary_single_cell import kinase_targets
    from forecast_class_i_a66 import CLOCKS, build_context, forecast, stimulus_excess_ratio
    from vhcell.rna_regulation_profiles import build_research_profile

    tol = {'tight': 1e-9, 'standard': 1e-8}[grade]
    context = build_context(tol)
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    document = libsbml.readSBMLFromString(xml)
    rates = kinase_targets(document.getModel())['MEK']
    a66 = read_json(A66)
    byl = read_json(BYL)
    require(a66['sbml_sha256'] == byl['parent_sha256'] == context[-1], 'Incompatible lipid fits')
    observed = read_json(BLOT)['markers']['ERK_activation']['mean_excess_ratio']

    def run(class_activity, mek_activity, times):
        for parameter, native in rates.values():
            context[0].roadrunner[parameter] = native * mek_activity
        return forecast(context, class_activity, tol, times)

    vehicle = run(1., 1., CLOCKS)
    minute = CLOCKS.index(1.)

    def summaries(arms, index):
        quantities = {}
        for name in ('ppERK_nmol', 'PIP3_total_nmol', 'ppAKT_nmol'):
            control = {s: v[name][minute] for s, v in vehicle.items()}
            drug = {s: v[name][index] for s, v in arms.items()}
            quantities[name] = dict(vehicle=control, drug=drug, direct=drug['EGF'] / control['EGF'],
                                    excess=stimulus_excess_ratio(control['EGF'], control['mock'],
                                                                 drug['EGF'], drug['mock']))
        return quantities

    trials = {}
    if donor_fit is None:
        def ratio(residual):
            if residual not in trials:
                arms = run(a66['fraction'], residual, [0, 1])
                trials[residual] = summaries(arms, -1)['ppERK_nmol']['excess']
            return trials[residual]
        lower, upper = ratio(0.), ratio(1.)
        require(lower < upper, 'Invalid activation orientation')
        bracketed = lower <= observed <= upper
        residual = (brentq(lambda r: ratio(r) - observed, 0., 1., xtol=1e-8) if bracketed
                    else min((0., 1.), key=lambda r: abs(ratio(r) - observed)))
    else:
        enrolled = read_json(donor_fit)
        require(enrolled['grade'] == 'tight' and enrolled['source_sha256'][A66.name] == sha(A66)
                and enrolled['target'] == observed, 'Different registered donor fit')
        residual, bracketed = enrolled['a66_mek_residual'], enrolled['bracketed']
    exponent = transfer_exponent(a66['fraction'], residual)
    profiles = {'vehicle': vehicle}
    comparisons = {}
    for name, class_activity, mek_activity in [
            ('A66', a66['fraction'], residual),
            ('alpelisib', byl['fraction'], effective_residual(byl['fraction'], exponent)),
            ('alpelisib_native', byl['fraction'], 1.)]:
        arms = run(class_activity, mek_activity, CLOCKS if name == 'A66' else [0, 1])
        profiles[name] = arms
        comparisons[name] = summaries(arms, minute if name == 'A66' else -1)
    error = abs(comparisons['A66']['ppERK_nmol']['excess'] - observed)
    if bracketed:
        require(error < 1e-4, f'Failed donor replay at rtol {tol}, absolute retained-fraction error {error}')
    inputs = [A66, BYL, BLOT, PLAN, Path(__file__)]
    if donor_fit:
        inputs.append(donor_fit)
    return dict(grade=grade, rtol=tol, donor_absolute_error=error, minutes=CLOCKS, alpelisib_minutes=[0, 1], target=observed, bracketed=bracketed,
                a66_mek_residual=residual, alpelisib_mek_residual=effective_residual(byl['fraction'], exponent),
                exponent=exponent, trials=trials, arms=profiles, ratios=comparisons, sbml_sha256=context[-1],
                source_sha256={p.name: sha(p) for p in inputs})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--grade', choices=['standard', 'tight'], required=True)
    cli.add_argument('--donor-fit', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    save(args.output, forecast_transfer(args.grade, args.donor_fit))
