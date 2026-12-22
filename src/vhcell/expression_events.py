"""Independent gross-birth observers on unchanged native expression dynamics.

Only source births that do not already consume material resources are accepted.
This permits a separately owned metabolic extension without charging twice.
Selected products must use the reviewed cytoplasmic nM/litre/second basis.
"""

from dataclasses import dataclass
import re

import libsbml
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix

from vhcell.expression_amounts import AmountCoordinates, AmountRHS, coordinates_from_sbml
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS


@dataclass(frozen=True)
class BirthEvent:
    name: str
    reaction: str
    product: str


def _unit_factor(model, identifier, kind):
    if identifier == kind:
        return 1.
    definition = model.getUnitDefinition(identifier)
    if definition is None or definition.getNumUnits() != 1:
        return None
    unit = definition.getUnit(0)
    if libsbml.UnitKind_toString(unit.getKind()) != kind or unit.getExponent() != 1:
        return None
    return unit.getMultiplier() * 10.**unit.getScale()


def _names(node):
    names = {node.getName()} if node.isName() else set()
    for index in range(node.getNumChildren()):
        names.update(_names(node.getChild(index)))
    return names


class NativeBirthEvents:
    """Append one cumulative nM-equivalent counter per distinct source birth.

    The original model receives exactly its native state vector. Counter rows
    depend on native kinetic-law species, and no native row depends on counters.
    They are observations, rather than new biological RNA/protein stock owners.
    Caller-owned source/sequence authentication and process contracts remain
    necessary; this adapter does not infer gene identity or expressed isoforms.
    """

    def __init__(self, sbml, initial_concentrations, events):
        events = tuple(events)
        if (not events or any(not isinstance(event, BirthEvent) or not isinstance(event.name, str)
                              or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,60}', event.name)
                              or any(not isinstance(getattr(event, key), str) or not getattr(event, key)
                                     for key in ['reaction', 'product']) for event in events)
                or any(len({getattr(event, key) for event in events}) != len(events)
                       for key in ['name', 'reaction', 'product'])):
            raise ValueError('Distinct named birth events, reactions and product owners are required')
        document = libsbml.readSBMLFromString(sbml)
        model = document.getModel()
        if model is None:
            raise ValueError('A readable native reaction model is required')
        if (_unit_factor(model, model.getTimeUnits(), 'second') != 1
                or (model.isSetExtentUnits() and _unit_factor(model, model.getExtentUnits(), 'mole') != 1e-9)
                or any(_unit_factor(model, compartment.getUnits() or model.getVolumeUnits(), 'litre') != 1
                       for compartment in model.getListOfCompartments())
                or any(_unit_factor(model, species.getSubstanceUnits() or model.getSubstanceUnits(), 'mole') != 1e-9
                       for species in model.getListOfSpecies())):
            raise ValueError('The reviewed native model requires uniform nM/litre/second coordinates')
        # SBML permits a kinetic law to refer to another reaction's rate. The
        # existing structural Jacobian handles direct species names only; such
        # a reference would hide transitive dependencies in BOTH native and
        # observer rows. Reject it throughout this bounded adapter's model.
        reaction_ids = {reaction.getId() for reaction in model.getListOfReactions()}
        for reaction in model.getListOfReactions():
            law = reaction.getKineticLaw()
            if law is None or law.getMath() is None:
                raise ValueError('Every native reaction requires an explicit kinetic law')
            if _names(law.getMath()) & reaction_ids:
                raise ValueError('Hidden reaction-rate dependencies are outside this structural Jacobian contract')
        dependencies = []
        for event in events:
            reaction, product = model.getReaction(event.reaction), model.getSpecies(event.product)
            if (reaction is None or product is None or product.getCompartment() != 'Cytoplasm'
                    or product.getBoundaryCondition() or product.getConstant() or product.getHasOnlySubstanceUnits()
                    or reaction.getReversible()
                    or reaction.getNumReactants() or reaction.getNumProducts() != 1
                    or reaction.getProduct(0).getSpecies() != event.product
                    or reaction.getProduct(0).getStoichiometry() != 1
                    or reaction.getKineticLaw() is None or reaction.getKineticLaw().getMath() is None):
                raise ValueError('Each reviewed cytoplasmic birth must have one product and no resource-consuming reactants')
            dependencies.append(_names(reaction.getKineticLaw().getMath()))
        self.base = ConcentrationRHS(sbml, initial_concentrations)
        self.events = events
        self.volume_litre = model.getCompartment('Cytoplasm').getSize()
        counter_names = tuple('cumulative_' + event.name + '_birth_reference' for event in events)
        if any(name in self.base.species for name in counter_names):
            raise ValueError('A cumulative observer identifier collides with a native state')
        reaction_ids = list(self.base.roadrunner.model.getReactionIds())
        self.reaction_indices = [reaction_ids.index(event.reaction) for event in events]
        self.species = (*self.base.species, *counter_names)
        self.initial_state = np.r_[self.base.initial_state, np.zeros(len(events))]
        indices = {name: index for index, name in enumerate(self.base.species)}
        rows, columns = [], []
        for row, names in enumerate(dependencies):
            for name in sorted(names & set(indices)):
                rows.append(row)
                columns.append(indices[name])
        event_pattern = csr_matrix((np.ones(len(rows), dtype=bool), (rows, columns)),
                                   shape=(len(events), len(indices)))
        self.sparsity = bmat([[self.base.sparsity, None],
                             [event_pattern, csr_matrix((len(events), len(events)))]], format='csr')
        self.calls = 0

    def __call__(self, time, state):
        state = np.asarray(state, dtype=float)
        if state.shape != self.initial_state.shape or not np.all(np.isfinite(state)) or not np.isfinite(time):
            raise ValueError('One finite full state vector and finite time are required before native evaluation')
        self.calls += 1
        count = len(self.events)
        native = self.base(time, state[:-count])
        rates = np.asarray(self.base.roadrunner.model.getReactionRates(), dtype=float)[self.reaction_indices]
        if not np.all(np.isfinite(native)) or not np.all(np.isfinite(rates)):
            raise ValueError('Native derivative or selected birth rate is nonfinite')
        return np.r_[native, rates / self.volume_litre]


def simulate_birth_events(sbml, initial_concentrations, times, events, *, rtol=1e-7):
    """Integrate exact amount coordinates with sparse native-scale differences."""
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not 2 <= len(times) <= 1001 or times[0] != 0
            or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0)
            or times[-1] > 86400 or not np.isfinite(rtol) or not 0 < rtol <= 1e-5):
        raise ValueError('Bounded increasing source-second times and a positive solver tolerance are required')
    rhs = NativeBirthEvents(sbml, initial_concentrations, events)
    count = len(rhs.events)
    mrnas = [name for name in rhs.base.species if name.startswith('m_')]
    source = coordinates_from_sbml(sbml, rhs.base.species, rhs.base.initial_state, mrnas)
    coordinates = AmountCoordinates(rhs.species, [*source.compartments, *(['Cytoplasm'] * count)],
        source.volumes, rhs.initial_state, mrnas, promoter_conservation_verified=True)
    amounts = AmountRHS(rhs, coordinates)
    native_jacobian = BoundedSparseJacobian(rhs)
    def jacobian(time, state):
        return coordinates.push_jacobian(native_jacobian(time, coordinates.decode(state)))
    solution = solve_ivp(amounts, (0, times[-1]), amounts.initial_state, t_eval=times,
                         method='BDF', rtol=rtol, atol=coordinates.scaled_atol(1e-12), jac=jacobian)
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError('Native birth-observer integration failed: ' + solution.message)
    concentrations = coordinates.decode(solution.y.T)
    rates = np.asarray([rhs(time, state)[-count:] * rhs.volume_litre * 1e-9
                        for time, state in zip(times, concentrations)])
    cumulative = solution.y[-count:].T.copy()
    if (not np.all(np.isfinite(concentrations)) or np.min(concentrations[:, :-count]) < -1e-9
            or not np.all(np.isfinite(rates)) or np.any(rates < 0)
            or not np.all(np.isfinite(cumulative)) or np.any(np.diff(cumulative, axis=0) < -1e-28)):
        raise RuntimeError('Finite/nonnegative native birth checks failed; no state or counter was clipped')
    return {'times': times.copy(), 'species': list(rhs.species), 'events': rhs.events,
            'native_concentrations': concentrations, 'cumulative_birth_mol': cumulative,
            'birth_rate_mol_s': rates, 'volume_litre': rhs.volume_litre,
            'nfev': solution.nfev, 'njev': solution.njev, 'nlu': solution.nlu,
            'scope': 'Independent gross native birth-event amounts; no new RNA/protein state writer or resource feedback.'}
