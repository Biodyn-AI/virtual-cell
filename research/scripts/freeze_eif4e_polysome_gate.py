"""Freeze the nine native translation sensitivities before reading the polysome arrays."""
from hashlib import sha256
import json
from math import isclose, isfinite, log2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = '0166d22b8da8dc9d588922af7fd84aa7f2152d4c06dbabf13f0ee36859697c6f'
MULTIPLES = [.1, .25, .5, .75, 1., 1.5, 2., 4.]


def relative_gate(free_eif4e, km, multiple):
    if any(not isfinite(x) or x <= 0 for x in (free_eif4e, km, multiple)):
        raise ValueError('Expected finite positive free factor, Michaelis constant and multiplier')
    return multiple*(km+free_eif4e)/(km+multiple*free_eif4e)


def predict():
    from fit_erk_rna_response import background, solve
    from run_ieg_translation_demand import audit_laws, REACTIONS
    from simulate_ieg_translation_metabolism import EXTRA_REACTIONS
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    xml, _ = build_research_profile(background(), 'flat90', ROOT/'results')
    if sha256(xml.encode()).hexdigest() != MODEL_SHA:
        raise ValueError('Base expression model changed')
    laws = audit_laws(xml, {**REACTIONS, **EXTRA_REACTIONS})
    medium = {k: {'E': 3.12, 'INS': 1722.}.get(k, 0.) for k in LIGANDS}
    rhs = ConcentrationRHS(xml, medium)
    hours = [0, 24, 48]
    solution = solve(rhs, rhs.initial_state, [h*60 for h in hours], 1e-8)
    idx = rhs.species.index('EIF4E')
    periods = {}
    for hour, state in zip(hours, solution.y.T):
        t = hour*3600.
        rhs(t, state)
        free = float(state[idx])
        baseline = {g: rhs.roadrunner[r['reaction']] for g, r in laws.items()}
        outputs = {}
        for multiplier in MULTIPLES:
            # Holding every other species fixed isolates native initiation sensitivity per RNA.
            changed = state.copy()
            changed[idx] *= multiplier
            rhs(t, changed)
            values = {}
            for gene, law in laws.items():
                expected = relative_gate(free, law['Km'], multiplier)
                live = rhs.roadrunner[law['reaction']]/baseline[gene]
                if not isclose(expected, live, rel_tol=1e-10):
                    raise ValueError('Native reaction did not reproduce the gate for '+gene)
                values[gene] = log2(live)
            outputs[str(multiplier)] = values
        periods[str(hour)] = dict(free_eif4e_nM=free, per_rna_birth_log2=outputs)
    return dict(model_sha256=MODEL_SHA, medium_nM=medium, condition_hours=hours, native_laws=laws,
                preparation=periods, protocol_sha256=sha256((ROOT/'docs/EIF4E_POLYSOME_PROTOCOL.md').read_bytes()).hexdigest())


if __name__ == '__main__':
    output = ROOT/'results/eif4e_polysome_gate_forecast.json'
    body = json.dumps(predict(), indent=2, sort_keys=True, allow_nan=False)+'\n'
    if output.exists() and output.read_text() != body:
        raise ValueError('Different gate forecast already saved')
    output.write_text(body)
    print(sha256(body.encode()).hexdigest())
