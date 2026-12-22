"""Register the matched whole-cell Ras-GTP sensitivity for the wild-type vector study."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

FIVE_ARM = '4ddca8a6619200a7d7c397659173c1db7366158c79b97fb7246fbe8194e0dea0'
SOURCE_FILES = {
    'PMC4336936.1.xml': 'e5ced86c7d7e6da987c4e0ea0175f77bd735c7d182b3df0478b2d2db33bac0c3',
    'PMC4336936.1.pdf': '4f35104407edc9f40f35767b9c8c26c6bbbdcc278b90b88f1fa0ea651ca871ca',
    'srep08535-f2.jpg': '9d4728137bb5610f131f4b32efbf76912c11ffeb3dea53a37ba930e802901c2f',
}


def fold_observers(treated, vehicle):
    a, b = treated['active'], vehicle['active']
    u, v = treated['total'], vehicle['total']
    require(all(len(x) == 2 and min(x) > 0 for x in [a, b, u, v]), 'Invalid Ras measurement')
    return dict(matched_active=a[1]/b[1], own_active=a[1]/a[0],
                matched_fraction=(a[1]/u[1])/(b[1]/v[1]), own_fraction=(a[1]/u[1])/(a[0]/u[0]))


def forecast(directory):
    import libsbml
    import numpy as np
    from audit_egfr_ras_input_flux import annotate
    from fit_erk_rna_response import background, solve
    from fit_hgf_signal_availability import trajectory
    from forecast_egf_sos_transfer import OUTPUT
    from forecast_mapk_acute_clock import cycle_rates, reset_cycle
    from simulate_egfr_kinase_block import OBS
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    require(all(sha(directory / name) == digest for name, digest in SOURCE_FILES.items()), 'Different KRAS source')
    require(sha(OUTPUT) == FIVE_ARM, 'Unverified SOS activities')
    registry = read_json(OUTPUT)
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    require(sha256(xml.encode()).hexdigest() == registry['parent_sha256'], 'Changed signaling background')
    doc = libsbml.readSBMLFromString(xml)
    model = doc.getModel()
    rhs = ConcentrationRHS(xml, {s: 0. for s in LIGANDS})
    active = annotate(model, rhs)[0]['RasT']
    with OBS.open() as source:
        multiplicity = {row['']: float(row['Ras']) for row in csv.DictReader(source, delimiter='\t')}
    total = np.array([multiplicity.get(s, 0.) * model.getCompartment(model.getSpecies(s).getCompartment()).getSize()
                      for s in rhs.species])
    require((total >= active).all() and (total > active).any(), 'Incomplete full Ras observer')
    weights = {'active': active, 'total': total}
    cycle = cycle_rates(model)
    arms = {}
    for label, (plc, sos, mapk) in registry['arm_settings'].items():
        for r in registry['PLC_reactions'].values():
            rhs.roadrunner[r['parameter']] = plc
        for r in registry['experimental_rate_constants'].values():
            rhs.roadrunner[r['parameter']] = r['rate'] * sos
        reset_cycle(rhs.roadrunner, cycle, mapk)
        arms[label] = {}
        for h in (12, 18, 24):
            start = solve(rhs, rhs.initial_state.copy(), [0, h * 60], 1e-9).y[:, -1]
            states = [trajectory(rhs, start, 'E', dose, [0, 10], 1e-9) for dose in (3.12, 0.)]
            treated, vehicle = [{name: (w @ curve).tolist() for name, w in weights.items()} for curve in states]
            arms[label][h] = dict(treated=treated, vehicle=vehicle, folds=fold_observers(treated, vehicle))
    return dict(arms=arms, source_sha256=SOURCE_FILES, donor_model_sha256=FIVE_ARM,
                parent_model_sha256=registry['parent_sha256'], observable_sha256=sha(OBS),
                plan_sha256=sha(ROOT/'docs/EGF_SOS_KRAS_PULLDOWN_PLAN.md'), code_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    path = RESULTS/'egf_sos_kras_stolze_forecast.json.gz'
    save(path, forecast(parser.parse_args().directory))
    print(sha(path))
