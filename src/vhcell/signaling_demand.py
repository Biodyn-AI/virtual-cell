"""One owned PTEN birth event with a cumulative amount and resource boundary."""

import libsbml
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix

from vhcell.expression_amounts import AmountCoordinates, AmountRHS, coordinates_from_sbml
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS


class PTENBirthRHS:
    """Extend native concentrations by a cytoplasmic-reference birth integral.

    Native mode changes no original derivative. Ablations replace only vTL102's
    contribution to PTEN, so resource demand and the owned protein birth agree.
    The extra coordinate is cumulative nM-equivalents; its amount map is exact.
    """

    def __init__(self, sbml, ligands, *, birth_mode='native'):
        if birth_mode not in {'native', 'fixed_initial_gate', 'off'}:
            raise ValueError('Unsupported PTEN birth mechanism')
        self.base = ConcentrationRHS(sbml, ligands)
        self.birth_mode = birth_mode
        document = libsbml.readSBMLFromString(sbml)
        model = document.getModel()
        def factor(identifier, kind):
            if identifier == kind:
                return 1.0
            definition = model.getUnitDefinition(identifier)
            if definition is None or definition.getNumUnits() != 1:
                return None
            unit = definition.getUnit(0)
            if libsbml.UnitKind_toString(unit.getKind()) != kind or unit.getExponent() != 1:
                return None
            return unit.getMultiplier() * 10.0 ** unit.getScale()
        if (factor(model.getTimeUnits(), 'second') != 1
                or factor(model.getCompartment('Cytoplasm').getUnits() or model.getVolumeUnits(), 'litre') != 1
                or any(factor(model.getSpecies(name).getSubstanceUnits() or model.getSubstanceUnits(), 'mole') != 1e-9
                       for name in ['PTEN', 'm_PTEN', 'EIF4E'])):
            raise ValueError('Physical birth conversion requires reviewed nM/litre/second units')
        reaction = model.getReaction('vTL102')
        if (reaction is None or reaction.getNumReactants() or reaction.getNumProducts() != 1
                or reaction.getProduct(0).getSpecies() != 'PTEN' or reaction.getProduct(0).getStoichiometry() != 1):
            raise ValueError('PTEN birth must be one unambiguous native production event')
        expected = 'k104_1 * m_PTEN * (EIF4E / (k104_2 + EIF4E)) * Cytoplasm'
        if libsbml.formulaToL3String(reaction.getKineticLaw().getMath()) != expected:
            raise ValueError('Native PTEN birth law differs from the reviewed mechanism')
        self.volume_litre = model.getCompartment('Cytoplasm').getSize()
        if any(model.getSpecies(name).getCompartment() != 'Cytoplasm' for name in ['m_PTEN', 'PTEN', 'EIF4E']):
            raise ValueError('This physical coupling requires its reviewed cytoplasmic species')
        self.k = model.getParameter('k104_1').getValue()
        self.half = model.getParameter('k104_2').getValue()
        if not np.isfinite(self.k) or self.k < 0 or not np.isfinite(self.half) or self.half <= 0:
            raise ValueError('Finite reviewed translation parameters are required')
        self.rna = self.base.species.index('m_PTEN')
        self.factor = self.base.species.index('EIF4E')
        self.protein = self.base.species.index('PTEN')
        self.reaction_index = list(self.base.roadrunner.model.getReactionIds()).index('vTL102')
        self.initial_gate = self.base.initial_state[self.factor] / (self.half + self.base.initial_state[self.factor])
        self.species = (*self.base.species, 'cumulative_PTEN_birth_cytoplasmic_reference')
        self.initial_state = np.append(self.base.initial_state, 0)
        row = csr_matrix(([True, True], ([0, 0], [self.rna, self.factor])), shape=(1, len(self.base.species)))
        self.sparsity = bmat([[self.base.sparsity, None], [row, csr_matrix((1, 1))]], format='csr')
        self.calls = 0

    def production_rate_nM_s(self, state):
        state = np.asarray(state, dtype=float)
        if state.ndim not in {1, 2} or state.shape[-1] != len(self.species) or not np.all(np.isfinite(state)):
            raise ValueError('One finite complete vector or trajectory is required')
        if self.birth_mode == 'off':
            return np.zeros_like(state[..., self.rna])
        gate = (self.initial_gate if self.birth_mode == 'fixed_initial_gate' else
                state[..., self.factor] / (self.half + state[..., self.factor]))
        return self.k * state[..., self.rna] * gate

    def __call__(self, time, state):
        state = np.asarray(state, dtype=float)
        if state.shape != self.initial_state.shape or not np.all(np.isfinite(state)) or not np.isfinite(time):
            raise ValueError('One finite complete state vector and finite time required before native evaluation')
        self.calls += 1
        original = self.base(time, state[:-1])
        native_birth = float(self.base.roadrunner.model.getReactionRates()[self.reaction_index]) / self.volume_litre
        selected_birth = native_birth if self.birth_mode == 'native' else self.production_rate_nM_s(state)
        if self.birth_mode != 'native':
            original[self.protein] += selected_birth - native_birth
        return np.append(original, selected_birth)


def simulate_birth_amounts(sbml, ligands, times, *, birth_mode='native', rtol=1e-7):
    """Integrate equivalent amount coordinates with a transformed sparse Jacobian."""
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not 2 <= len(times) <= 1001 or times[0] != 0 or not np.all(np.isfinite(times))
            or not np.all(np.diff(times) > 0) or times[-1] > 86400 or not 0 < rtol <= 1e-5):
        raise ValueError('Bounded increasing source-second times and numerical tolerance required')
    rhs = PTENBirthRHS(sbml, ligands, birth_mode=birth_mode)
    mrnas = [name for name in rhs.base.species if name.startswith('m_')]
    source_map = coordinates_from_sbml(sbml, rhs.base.species, rhs.base.initial_state, mrnas)
    coordinates = AmountCoordinates(rhs.species, [*source_map.compartments, 'Cytoplasm'], source_map.volumes,
                                    rhs.initial_state, mrnas, promoter_conservation_verified=True)
    amounts = AmountRHS(rhs, coordinates)
    native_jacobian = BoundedSparseJacobian(rhs)
    def jacobian(time, state):
        return coordinates.push_jacobian(native_jacobian(time, coordinates.decode(state)))
    solution = solve_ivp(amounts, (0, times[-1]), amounts.initial_state, t_eval=times,
                         method='BDF', rtol=rtol, atol=coordinates.scaled_atol(1e-12), jac=jacobian)
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError('Expression/amount integration failed: ' + solution.message)
    concentrations = coordinates.decode(solution.y.T)
    rates = rhs.production_rate_nM_s(concentrations) * rhs.volume_litre * 1e-9
    cumulative = solution.y[-1].copy()
    if (not np.all(np.isfinite(concentrations)) or np.min(concentrations[:, :-1]) < -1e-9
            or not np.all(np.isfinite(rates)) or np.any(rates < 0) or np.any(np.diff(cumulative) < -1e-28)):
        raise RuntimeError('Finite/nonnegative birth and amount checks failed; no values clipped')
    return {'times': times, 'species': list(rhs.species), 'native_concentrations': concentrations,
            'cumulative_birth_mol': cumulative, 'birth_rate_mol_s': rates,
            'volume_litre': rhs.volume_litre, 'birth_mode': birth_mode,
            'nfev': solution.nfev, 'njev': solution.njev, 'nlu': solution.nlu,
            'scope': 'Gross reference-ORF incorporation per owned native PTEN birth; no processing/recycling credit.'}
