"""Forecast native EGFR-bound GRB2 occupancy on the held Hartman control IP time course."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from forecast_egf_sos_kras import FIVE_ARM
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

SOURCES = {'PMC3538112.1.xml': '69be1b6a3d3683c2e5e1f18e74f7411953a66c28433904997fd2381271d1a290',
           'nihms396874f2d.jpg': '1ab480c2479fff346d35a08b20d58f1e6f2fb44c9570d5cec57f30bec32bff2d'}


def capture_weights(rows):
    output = {}
    for row in rows:
        egfr = float(row['E1'])
        require(row[''] not in output and egfr >= 0, 'Duplicate species or negative receptor count')
        output[row['']] = (float(row['G2']) if egfr else 0., egfr, float(row['SOS']) if egfr else 0.)
    return output


def forecast(directory):
    import libsbml
    import numpy as np
    from fit_erk_rna_response import background, solve
    from fit_hgf_signal_availability import trajectory
    from forecast_egf_sos_transfer import OUTPUT
    from forecast_mapk_acute_clock import cycle_rates, reset_cycle
    from simulate_egfr_kinase_block import OBS
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    require(all(sha(directory/name) == digest for name,digest in SOURCES.items()), 'Changed Hartman source')
    require(sha(OUTPUT) == FIVE_ARM, 'Different SOS forecast enrollment')
    registered = read_json(OUTPUT)
    xml, _ = build_research_profile(background(), 'flat90-pol2', RESULTS)
    require(sha256(xml.encode()).hexdigest() == registered['parent_sha256'], 'Changed basal model')
    doc = libsbml.readSBMLFromString(xml)
    model = doc.getModel()
    rhs = ConcentrationRHS(xml, {s: 0. for s in LIGANDS})
    with OBS.open() as stream:
        indexed = capture_weights(csv.DictReader(stream, delimiter='\t'))
    families = np.array([indexed.get(s, (0., 0., 0.)) for s in rhs.species]).T
    volumes = [model.getCompartment(model.getSpecies(s).getCompartment()).getSize() for s in rhs.species]
    observers = families * volumes
    require(np.count_nonzero(families[0]) >=16 and np.all(families[0]>=families[2]), 'Incorrect adaptor ledger')
    mapk = cycle_rates(model)
    arms = {}
    for arm, (p,s,c) in registered['arm_settings'].items():
        for rx in registered['PLC_reactions'].values():
            rhs.roadrunner[rx['parameter']] = p
        for rx in registered['experimental_rate_constants'].values():
            rhs.roadrunner[rx['parameter']] = rx['rate']*s
        reset_cycle(rhs.roadrunner, mapk, c)
        arms[arm] = {}
        for h, ins in [(12,0.), (18,0.), (24,0.), (18,1722.)]:
            initial = rhs.initial_state.copy()
            initial[rhs.species.index('INS')] = ins
            prepared = solve(rhs, initial, [0,h*60], 1e-9).y[:,-1]
            curve = trajectory(rhs, prepared, 'E', 1.56, [0,2,5], 1e-9)
            bound,receptor,sos = observers @ curve
            require(min(bound)>=0 and min(receptor)>0 and min(sos)>=0, 'Invalid receptor-capture amount')
            ratio = bound/receptor
            arms[arm][f'{h}h_{int(ins)}nM'] = dict(GRB2_bound_nmol=bound.tolist(), EGFR_nmol=receptor.tolist(),
                SOS_bound_nmol=sos.tolist(), GRB2_per_EGFR=ratio.tolist(),
                basal_bound_molecules=bound[0]*6.02214076e14,
                ratio_2_over_0=ratio[1]/ratio[0] if ratio[0]>0 else None,
                ratio_5_over_0=ratio[2]/ratio[0] if ratio[0]>0 else None,
                ratio_5_over_2=ratio[2]/ratio[1] if ratio[1]>0 else None)
    return dict(minutes=[0,2,5], arms=arms, sources=SOURCES,
                GRB2_complex_ids=[s for s in rhs.species if indexed.get(s,(0.,))[0]],
                enrollment_sha256=sha(ROOT/'docs/EGFR_GRB2_OCCUPANCY_ENROLLMENT.md'),
                SOS_arm_sha256=FIVE_ARM, observable_sha256=sha(OBS), code_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    path = RESULTS/'egf_grb2_hartman_forecast.json.gz'
    save(path, forecast(parser.parse_args().directory))
    print(sha(path))
