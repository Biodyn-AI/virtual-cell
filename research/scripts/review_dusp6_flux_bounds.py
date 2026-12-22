"""Independent LP and saved-trajectory audit of F16BP bounds and DUSP6 birth demand."""
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vhcell import glycolysis_minute_reference_v1 as glycolysis

SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
BASELINE = 'runs/dusp6_atp_contrast_ledger_v3/raw.npz'
FORMS = ('MKP3', 'pERK_MKP3', 'ppERK_MKP3')
# Charging costs one ATP per residue. Two NTP hydrolyses per added peptide bond.
CHAIN = {'ATP': -381, 'AMP': 381, 'PPi_accounting': 381, 'NTP': -760, 'NDP': 760, 'Phosphate': 760}


def maximum_concentration(matrix, initial_M, target_index, bounds):
    """Allow arbitrary reaction extents; optimize in mM for solver scaling."""
    initial_mM = np.asarray(initial_M) * 1000
    optimal = linprog(-matrix[target_index], A_ub=-matrix, b_ub=initial_mM, bounds=bounds, method='highs')
    if not optimal.success:
        raise ValueError(optimal.message)
    return float((initial_mM[target_index] - optimal.fun) / 1000)


def meter_residuals(initial, final, volume_L):
    extent_M = (final['protein_birth_meter'] - initial['protein_birth_meter']) / volume_L
    return {name: float((final[name] - initial[name]) - CHAIN[name] * extent_M)
            for name in ('NTP', 'NDP', 'PPi_accounting')}


def read_json(path):
    return json.loads((ROOT / path).read_bytes())


def phosphate_review():
    saved = read_json('results/egf_glycolysis_regulation.json')
    certificate = read_json('results/egf_glycolysis_phosphate_bound.json')
    names = [*glycolysis.STATE_NAMES, 'PPi_accounting']
    rates = list(glycolysis.RATE_NAMES)
    matrix = np.vstack((glycolysis.STOICHIOMETRY, np.zeros(len(rates))))
    # Retain forward chain and PPi hydrolysis as separately optional columns.
    chain = np.array([CHAIN.get(n, 0) for n in names])
    hydrolysis = np.array([{'Phosphate': 2, 'PPi_accounting': -1}.get(n, 0) for n in names])
    j = names.index('F16BP')
    weights = np.array([certificate['proof']['weights'].get(n, 0) for n in names])
    extended_weights = weights + np.array([{'NTP': 1, 'Phosphocreatine': 1, 'PPi_accounting': 2}.get(n, 0) for n in names])
    assert np.all(extended_weights @ matrix == 0) and extended_weights @ chain == extended_weights @ hydrolysis == 0
    output = {}
    for grade, control in saved['controls'].items():
        states = control['states']
        initial = [states[0][saved['state_names'].index(name)] for name in names]
        output[grade] = {}
        for allowed in ((), ('NDPK',), ('CK',), ('NDPK','CK')):
            selected = [i for i, name in enumerate(rates) if name not in ('NDPK','CK') or name in allowed]
            chosen = np.column_stack([matrix[:, selected], chain])
            bounds = [(None, None)]*len(selected) + [(0, None)]
            # All three groups of phosphoryl stocks become mutually available
            # in this last relaxation, even with pyrophosphatase admitted.
            if len(allowed) == 2:
                chosen = np.column_stack([chosen, hydrolysis])
                bounds.append((0, None))
            fbp_max = maximum_concentration(chosen, initial, j, bounds)
            ratios = {str(h): fbp_max / states[saved['minutes'].index(h*60)][j] for h in (24,48)}
            if not allowed:
                assert all(abs(fbp_max-r['maximum_F16BP_M']) < 1e-12
                           for r in certificate['checks'] if r['precision']==grade)
            if len(allowed) == 2:
                adenylate = sum(initial[names.index(n)] for n in ['ATP','ADP','AMP'])
                assert abs(fbp_max-(extended_weights @ initial - adenylate)/2) < 1e-12
            assert all(ratios[str(r['hours'])] < r['observed_fold']
                       for r in certificate['checks'] if r['precision']==grade)
            output[grade]['+'.join(allowed) or 'closed'] = {'max_F16BP_M': fbp_max, 'max_fold_at_hours': ratios}
    return output


def stock_review():
    model = ET.parse(ROOT/SOURCE).find('.//{*}model')
    comps = {c.attrib['id']: float(c.attrib['size']) for c in model.findall('.//{*}compartment')}
    params = {p.attrib['id']: float(p.attrib['value']) for p in model.findall('.//{*}parameter')}
    species = {s.attrib['id']: s for s in model.findall('.//{*}species')}
    volume = comps['Cytoplasm']
    assay = read_json('results/dusp6_protein_baseline_comparison.json')['comparison']
    copies_per_nM = volume * 1e-9 * float(assay['model_Avogadro_per_mol'])
    assert volume == float(assay['model_reference_volume_L'])
    with np.load(ROOT / BASELINE, allow_pickle=False) as archive:
        baseline = archive['fine_baseline_states'][:,-1]
    outputs = {}
    for mode in ('high_translation','slow_degradation'):
        d = read_json('results/dusp6_feedback_'+mode+'.json')
        names = d['metabolic_state_names']
        assert d['metabolic_state_units'] == ['M']*(len(names)-1) + ['mol']
        initial = dict(zip(names, baseline, strict=True))
        c0 = d['cases'][0]
        assumption = d['protein_stock_assumption']
        # Evaluate the four actual source reaction expressions in amount units.
        # The original free loss multiplies cytoplasmic MKP3 by nuclear volume.
        E = float(species['EIF4E'].attrib['initialConcentration'])
        birth = params['k94_1']*c0['m_DUSP6_nM'][0]*E/(params['k94_2']+E)*volume
        original = {'vTL92':birth, 'vTLCd78':params['k221']*c0['MKP3'][0]*comps['Nucleus'],
                    'vPd76':params['k2425']*c0['pERK_MKP3'][0]*volume,
                    'vPd77':params['k2426']*c0['ppERK_MKP3'][0]*volume}
        assert all(math.isclose(v, assumption['original_rates_nmol_s'][k], rel_tol=1e-12) for k,v in original.items())
        original[assumption['scaled_reaction']] *= assumption['multiplier']
        imbalance = original['vTL92'] - sum(original[k] for k in ('vTLCd78', 'vPd76', 'vPd77'))
        assert abs(imbalance)/original['vTL92'] < 1e-12
        rows = []
        for c in d['cases']:
            pool = np.sum([c[name] for name in FORMS], axis=0) * copies_per_nM
            assert abs(pool[0]-float(assay['observed_copies_per_cell'])) < 1e-9
            for time, state in zip(d['metabolic_times_minutes'], c['metabolic_states'], strict=True):
                end = dict(zip(names, state, strict=True))
                residuals = meter_residuals(initial, end, volume)
                assert max(map(abs, residuals.values())) < 1e-13
                b = end['protein_birth_meter'] - initial['protein_birth_meter']
                rows.append({'dose_nM':c['dose_nM'], 'hours':time/60, 'basal_copies':float(pool[0]),
                             'end_cell_copies':float(pool[c['minutes'].index(time)]),
                             'cumulative_birth_mol':float(b),'cumulative_chain_equivalents':float(b*float(assay['model_Avogadro_per_mol'])),
                             'ATP_charged_mol':381*float(b),'NTP_hydrolyzed_mol':760*float(b),
                             'max_molar_residual_NTP_NDP_PPi':max(map(abs,residuals.values()))})
        outputs[mode] = {'initial_amount_balance_nmol_s':imbalance,'cases':rows}
    return outputs


if __name__ == '__main__':
    paths = [SOURCE, BASELINE, 'results/egf_glycolysis_regulation.json', 'results/egf_glycolysis_phosphate_bound.json',
             'results/dusp6_feedback_high_translation.json','results/dusp6_feedback_slow_degradation.json',
             'results/dusp6_protein_baseline_comparison.json','src/vhcell/glycolysis_minute_reference_v1.py']
    print(json.dumps({'phosphate_relaxation':phosphate_review(),'protein':stock_review(),
                      'input_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}},
                     indent=2,allow_nan=False))
