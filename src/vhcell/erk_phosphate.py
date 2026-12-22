"""Observe native ERK-bound phosphate stocks and three gross extent ledgers.

These counters are mol activation-phosphate equivalents. They do not create a
free-Pi pool, ATP consumption reaction, protein formula, or new biological state.
"""

import hashlib
from numbers import Integral

import libsbml
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix

from vhcell.expression_amounts import AmountCoordinates, AmountRHS, coordinates_from_sbml
from vhcell.expression_events import _names, _unit_factor
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

COUNTERS = ('ERK_phosphate_addition', 'ERK_dephosphorylation_release_equivalent',
            'ERK_phosphoprotein_loss')
NATIVE_SHA256 = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'


class PhosphateLedger:
    """Derive weighted reaction deltas from explicit caller-owned state meaning.

    Negative deltas in declared pure protein exits belong to loss, with no Pi
    recycling credit. Other negative deltas are formal phosphate-removal
    equivalents. A native ERK application must authenticate its exact source
    audit with ledger_from_audit; arbitrary positive deltas alone imply no ATP.
    """

    def __init__(self, sbml, species_weights, loss_reactions):
        document = libsbml.readSBMLFromString(sbml); model = document.getModel()
        if model is None or any(document.getError(index).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
                for index in range(document.getNumErrors())):
            raise ValueError('Readable reaction-only SBML is required')
        if (any([model.getNumRules(), model.getNumEvents(), model.getNumInitialAssignments(), model.getNumFunctionDefinitions()])
                or model.isSetConversionFactor()
                or any(item.isSetConversionFactor() for item in model.getListOfSpecies())):
            raise ValueError('Hidden state updates or conversion factors are unsupported')
        if (not species_weights or any(not isinstance(weight, Integral) or isinstance(weight, bool) or not 0 <= weight <= 2
                or model.getSpecies(name) is None for name, weight in species_weights.items())):
            raise ValueError('Explicit existing states and integer zero/one/two phosphate weights are required')
        losses = tuple(loss_reactions)
        if len(set(losses)) != len(losses) or any(model.getReaction(name) is None for name in losses):
            raise ValueError('Distinct existing protein-loss reactions are required')
        if (_unit_factor(model, model.getTimeUnits(), 'second') != 1
                or (model.isSetExtentUnits() and _unit_factor(model, model.getExtentUnits(), 'mole') != 1e-9)
                or any(_unit_factor(model, item.getUnits() or model.getVolumeUnits(), 'litre') != 1
                    or not item.getConstant() or not np.isfinite(item.getSize()) or item.getSize() <= 0
                    for item in model.getListOfCompartments())
                or any(_unit_factor(model, item.getSubstanceUnits() or model.getSubstanceUnits(), 'mole') != 1e-9
                    for item in model.getListOfSpecies())):
            raise ValueError('Uniform native nmol/litre/second units and constant positive volumes are required')
        self.source_sha256 = hashlib.sha256(sbml.encode()).hexdigest()
        self.weights = {name: int(weight) for name, weight in species_weights.items()}
        self.local_scales = {}
        for name in self.weights:
            species = model.getSpecies(name)
            if species.getBoundaryCondition() or species.getConstant() or species.getHasOnlySubstanceUnits():
                raise ValueError('The phosphate inventory needs dynamic concentration-valued source states')
            self.local_scales[name] = model.getCompartment(species.getCompartment()).getSize()*1e-9
        self.volume_litre = model.getCompartment('Cytoplasm').getSize() if model.getCompartment('Cytoplasm') else None
        if self.volume_litre is None: raise ValueError('The reference counter volume requires Cytoplasm')
        self.reaction_ids = tuple(item.getId() for item in model.getListOfReactions())
        reaction_names = set(self.reaction_ids)
        self.coefficients = np.zeros((3, len(self.reaction_ids)))
        self.dependencies = [set(), set(), set()]
        self.incident = {}
        for index, reaction in enumerate(model.getListOfReactions()):
            law = reaction.getKineticLaw()
            if law is None or law.getMath() is None or _names(law.getMath()) & reaction_names:
                raise ValueError('Explicit kinetics without hidden reaction-rate dependencies are required')
            net, sides = {}, []
            for sign, participants in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
                side = {}
                for participant in participants:
                    if not participant.getConstant() or participant.isSetStoichiometryMath():
                        raise ValueError('A constant explicit stoichiometry is required')
                    name, value = participant.getSpecies(), participant.getStoichiometry()
                    side[name] = side.get(name, 0)+value
                    net[name] = net.get(name, 0)+sign*value
                sides.append(side)
            delta = sum(value*self.weights.get(name, 0) for name, value in net.items())
            if set(net) & set(self.weights):
                self.incident[reaction.getId()] = {'reactants': sides[0], 'products': sides[1],
                    'delta': delta, 'kinetic_law': libsbml.formulaToL3String(law.getMath())}
            if reaction.getId() in losses and (reaction.getNumProducts() or not reaction.getNumReactants() or delta > 0):
                raise ValueError('Protein loss must be a declared pure exit with no phosphate gain')
            if delta:
                if reaction.getReversible(): raise ValueError('Gross counters require separately directed irreversible events')
                owner = 0 if delta > 0 else (2 if reaction.getId() in losses else 1)
                self.coefficients[owner, index] = abs(delta)
                self.dependencies[owner].update(_names(law.getMath()))

    def inventory_coefficients(self, species_order):
        if len(set(species_order)) != len(species_order) or not set(self.weights).issubset(species_order):
            raise ValueError('The complete native weighted inventory order is required')
        return np.array([self.weights.get(name, 0)*self.local_scales.get(name, 0) for name in species_order])


def ledger_from_audit(sbml, audit):
    """Authenticate the native 22-state/82-reaction interpretation, without JIT."""
    if (hashlib.sha256(sbml.encode()).hexdigest() != NATIVE_SHA256
            or audit.get('passed_source_metadata_checks') is not True
            or audit['input_sha256']['data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'] != NATIVE_SHA256):
        raise ValueError('The exact audited native ERK source is required')
    weights = {name: record['activation_phosphate_ledger_weight'] for name, record in audit['source_erk_species'].items()}
    ledger = PhosphateLedger(sbml, weights, audit['complete_formal_inventory']['death_or_sink_reactions'])
    expected = {record['id']: {'reactants': record['reactants'], 'products': record['products'],
        'delta': record['ERK_activation_phosphate_ledger_delta'], 'kinetic_law': record['kinetic_law']}
        for record in audit['all_ERK_incident_reactions']}
    if len(weights) != 22 or len(expected) != 82 or ledger.incident != expected:
        raise ValueError('The complete audited native phosphate inventory or reaction partition differs')
    return ledger


class NativePhosphateObserver:
    """Append three concentration-reference observers; native rows pass through."""

    def __init__(self, sbml, initial_concentrations, ledger):
        if ledger.source_sha256 != hashlib.sha256(sbml.encode()).hexdigest():
            raise ValueError('The ledger belongs to another source model')
        self.base = ConcentrationRHS(sbml, initial_concentrations)
        self.ledger, self.volume_litre = ledger, ledger.volume_litre
        self.counter_names = tuple('cumulative_'+name+'_reference' for name in COUNTERS)
        if set(self.counter_names) & set(self.base.species): raise ValueError('A counter name collides with a native state')
        self.species = (*self.base.species, *self.counter_names)
        self.initial_state = np.r_[self.base.initial_state, np.zeros(3)]
        native_reactions = list(self.base.roadrunner.model.getReactionIds())
        self.reaction_indices = [native_reactions.index(name) for name in ledger.reaction_ids]
        self.inventory_vector = ledger.inventory_coefficients(self.base.species)
        indices = {name: index for index, name in enumerate(self.base.species)}
        rows, columns = [], []
        for row, names in enumerate(ledger.dependencies):
            for name in sorted(names & set(indices)): rows.append(row); columns.append(indices[name])
        pattern = csr_matrix((np.ones(len(rows), dtype=bool), (rows, columns)), shape=(3, len(indices)))
        self.sparsity = bmat([[self.base.sparsity, None], [pattern, csr_matrix((3, 3))]], format='csr')
        self.calls = 0

    def __call__(self, time, state):
        state = np.asarray(state, dtype=float)
        if state.shape != self.initial_state.shape or not np.all(np.isfinite(state)) or not np.isfinite(time):
            raise ValueError('A finite complete state and time are required before native evaluation')
        self.calls += 1
        native = self.base(time, state[:-3])
        extents = np.asarray(self.base.roadrunner.model.getReactionRates(), dtype=float)[self.reaction_indices]
        if not np.all(np.isfinite(native)) or not np.all(np.isfinite(extents)):
            raise ValueError('Native derivatives or extents are nonfinite')
        return np.r_[native, (self.ledger.coefficients@extents)/self.volume_litre]


def simulate_phosphate_ledger(sbml, initial_concentrations, times, ledger, *, rtol=1e-7):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not 2 <= len(times) <= 1001 or times[0] != 0
            or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0) or times[-1] > 86400
            or not np.isfinite(rtol) or not 0 < rtol <= 1e-5):
        raise ValueError('Bounded increasing native-second output times and solver tolerance are required')
    rhs = NativePhosphateObserver(sbml, initial_concentrations, ledger)
    instantaneous_errors = []
    for nearby in [False, True]:
        state = rhs.initial_state.copy()
        if nearby: state[:-3] += 1e-8*np.maximum(abs(state[:-3]), 1e-4)
        state[-3:] = [1, 2, 3]  # Observer coordinates must have no native influence.
        evaluated = rhs(0, state); native = rhs.base(0, state[:-3])
        if not np.array_equal(evaluated[:-3], native): raise RuntimeError('An observer changed a native derivative')
        gross = evaluated[-3:]*rhs.volume_litre*1e-9
        stock_terms = rhs.inventory_vector*native
        stock_rate = float(np.sum(stock_terms))
        # Conserving transport has large opposing local derivatives and zero
        # gross counters. Scale cancellation by its terms, not by the zero net.
        activity = max(np.sum(abs(stock_terms)), np.sum(abs(gross)))
        instantaneous_errors.append(abs(stock_rate-gross@[1, -1, -1])/(1e-30+1e-12*activity))
    if max(instantaneous_errors) > 1: raise RuntimeError('Instantaneous native phosphate identity failed')
    mrnas = [name for name in rhs.base.species if name.startswith('m_')]
    source = coordinates_from_sbml(sbml, rhs.base.species, rhs.base.initial_state, mrnas)
    coordinates = AmountCoordinates(rhs.species, [*source.compartments, 'Cytoplasm', 'Cytoplasm', 'Cytoplasm'],
        source.volumes, rhs.initial_state, mrnas, promoter_conservation_verified=True)
    amounts = AmountRHS(rhs, coordinates); native_jacobian = BoundedSparseJacobian(rhs)
    def jacobian(time, state):
        return coordinates.push_jacobian(native_jacobian(time, coordinates.decode(state)))
    solution = solve_ivp(amounts, (0, times[-1]), amounts.initial_state, t_eval=times,
        method='BDF', rtol=rtol, atol=coordinates.scaled_atol(1e-12), jac=jacobian)
    if not solution.success or len(solution.t) != len(times): raise RuntimeError('Native phosphate observer failed: '+solution.message)
    concentrations = coordinates.decode(solution.y.T); cumulative = solution.y[-3:].T.copy()
    rates = np.array([rhs(time, state)[-3:]*rhs.volume_litre*1e-9 for time, state in zip(times, concentrations)])
    inventory = concentrations[:, :-3]@rhs.inventory_vector
    balance = inventory-inventory[0]-cumulative[:, 0]+cumulative[:, 1]+cumulative[:, 2]
    scale = 1e-26+1e-8*np.maximum.reduce([np.full_like(inventory, abs(inventory[0])), abs(inventory), np.sum(abs(cumulative), axis=1)])
    normalized = float(np.max(abs(balance)/scale))
    if (not np.all(np.isfinite(concentrations)) or np.min(concentrations[:, :-3]) < -1e-9
            or not np.all(np.isfinite(rates)) or np.any(rates < 0)
            or not np.all(np.isfinite(cumulative)) or np.any(np.diff(cumulative, axis=0) < -1e-28)
            or not np.isfinite(normalized) or normalized > 1):
        raise RuntimeError('Finite/nonnegative/linear-inventory checks failed; no state or counter was clipped')
    return {'times': times.copy(), 'species': list(rhs.species), 'counters': list(COUNTERS),
        'native_concentrations': concentrations, 'cumulative_phosphate_mol': cumulative,
        'phosphate_rate_mol_s': rates, 'phosphate_inventory_mol': inventory,
        'inventory_balance_error_mol': balance, 'maximum_inventory_balance_normalized_error': normalized,
        'native_RHS_initial_and_nearby_bitwise_unchanged': True,
        'instantaneous_inventory_identity_maximum_normalized_error': float(max(instantaneous_errors)),
        'volume_litre': rhs.volume_litre, 'nfev': solution.nfev, 'njev': solution.njev, 'nlu': solution.nlu,
        'scope': 'Formal source activation-phosphate-equivalent observers; dephosphorylation and unrecycled protein loss remain separate. No ATP/Pi state writer or energy feedback.'}
