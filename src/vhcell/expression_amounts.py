"""An invertible expression-coordinate map, not a physical model correction.

RNA follows the hybrid source's cytoplasmic-reference amount convention.
Other concentrations become local SBML amount coordinates. Conserved nonzero
promoter pools become effective fractions; they are never physical DNA counts.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix

AVOGADRO_SI = 6.02214076e23
AVOGADRO_SOURCE = 6.023e23


class AmountCoordinates:
    """A constant nonsingular diagonal map q=D*c with explicit quantity kinds."""

    def __init__(self, species_ids, compartments, volumes_litre, initial_concentrations,
                 mrna_ids, *, promoter_conservation_verified=False):
        self.species = tuple(species_ids)
        self.compartments = tuple(compartments)
        self.volumes = dict(volumes_litre)
        initial = np.asarray(initial_concentrations, dtype=float)
        mrna_ids = set(mrna_ids)
        if (len(set(self.species)) != len(self.species) or initial.shape != (len(self.species),) or
                len(self.compartments) != len(self.species) or not np.all(np.isfinite(initial)) or
                not mrna_ids.issubset(self.species) or "Cytoplasm" not in self.volumes or
                any(not np.isfinite(value) or value <= 0 for value in self.volumes.values()) or
                any(compartment not in self.volumes for compartment in self.compartments)):
            raise ValueError("Complete unique states, positive constant volumes and finite initials are required.")
        indices = {name: index for index, name in enumerate(self.species)}
        active = {name[3:] for name in self.species if name.startswith("ag_")}
        inactive = {name[3:] for name in self.species if name.startswith("ig_")}
        if active != inactive:
            raise ValueError("Incomplete effective promoter pairs.")
        if active and not promoter_conservation_verified:
            raise ValueError("Fraction coordinates require an independent promoter conservation proof.")
        promoter_totals = {}
        for name in active:
            left, right = indices["ag_" + name], indices["ig_" + name]
            if self.compartments[left] != self.compartments[right] or np.any(initial[[left, right]] < 0):
                raise ValueError("Promoter pairs need one compartment and nonnegative native initials.")
            promoter_totals[name] = float(initial[left] + initial[right])
        self.scales, self.metadata = np.empty(len(self.species)), []
        for index, (name, compartment) in enumerate(zip(self.species, self.compartments)):
            actual_volume = self.volumes[compartment]
            reference_volume = actual_volume
            kind, unit, local = "local_SBML_amount_coordinate", "mol", True
            total = None
            if name in mrna_ids:
                reference_volume = self.volumes["Cytoplasm"]
                scale = reference_volume * 1e-9
                kind = "cytoplasmic_reference_RNA_amount"
                local = reference_volume == actual_volume
            elif name.startswith(("ag_", "ig_")):
                total = promoter_totals[name[3:]]
                scale = 1 / total if total > 0 else 1.0
                kind = "effective_promoter_fraction" if total > 0 else "zero_pool_native_promoter_coordinate"
                unit = "dimensionless" if total > 0 else "native_nM_coordinate"
                reference_volume, local = None, False
            else:
                scale = actual_volume * 1e-9
            self.scales[index] = scale
            self.metadata.append({"id": name, "index": index, "compartment": compartment,
                "actual_volume_litre": actual_volume, "reference_volume_litre": reference_volume,
                "quantity_kind": kind, "coordinate_unit": unit, "scale_from_native_nM": scale,
                "matches_actual_local_amount": local,
                "native_initial_promoter_pool_nM": total,
                "native_initial_concentration_nM": float(initial[index]),
                "initial_coordinate_value": float(initial[index] * scale),
                "extent_to_coordinate_factor": scale / actual_volume,
                "physical_molecular_identity_or_DNA_count_validated": False})
        if not np.all(np.isfinite(self.scales)) or np.any(self.scales <= 0):
            raise ValueError("Coordinate map must be finite and invertible.")

    def _array(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim not in {1, 2} or values.shape[-1] != len(self.species) or not np.all(np.isfinite(values)):
            raise ValueError("Finite state vectors/trajectories in exact native state order are required.")
        return values

    def encode(self, concentrations):
        return self._array(concentrations) * self.scales

    def decode(self, coordinates):
        return self._array(coordinates) / self.scales

    def scaled_atol(self, native_atol):
        tolerances = np.broadcast_to(np.asarray(native_atol, dtype=float), self.scales.shape)
        if not np.all(np.isfinite(tolerances)) or np.any(tolerances <= 0):
            raise ValueError("Positive finite native absolute tolerances are required.")
        return tolerances * self.scales

    def push_jacobian(self, native_jacobian):
        matrix = csc_matrix(native_jacobian)
        if matrix.shape != (len(self.species), len(self.species)) or not np.all(np.isfinite(matrix.data)):
            raise ValueError("A finite complete native concentration Jacobian is required.")
        return matrix.multiply(self.scales[:, None]).multiply((1 / self.scales)[None, :]).tocsc()


def coordinates_from_sbml(sbml: str, species_ids, initial_concentrations, mrna_ids) -> AmountCoordinates:
    """Read final compartments and prove promoter conservation before labeling fractions."""
    import libsbml
    document = libsbml.readSBMLFromString(sbml)
    model = document.getModel()
    if model is None or any(document.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR for i in range(document.getNumErrors())):
        raise ValueError("Unreadable native SBML cannot define coordinates.")
    if model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments():
        raise ValueError("Hidden state updates prevent this reaction-only conservation contract.")
    if model.isSetConversionFactor() or any(item.isSetConversionFactor() for item in model.getListOfSpecies()):
        raise ValueError("Conversion factors are outside this native conservation contract.")
    volumes = {item.getId(): item.getSize() for item in model.getListOfCompartments()}
    if any(not item.getConstant() for item in model.getListOfCompartments()):
        raise ValueError("Variable volumes are outside this constant-coordinate contract.")
    compartments = []
    for name in species_ids:
        species = model.getSpecies(name)
        if (species is None or species.getHasOnlySubstanceUnits() or
                species.getBoundaryCondition() or species.getConstant()):
            raise ValueError("Only the native concentration-valued species are supported.")
        compartments.append(species.getCompartment())
    for reaction in model.getListOfReactions():
        net = {}
        for sign, participants in [(-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())]:
            for participant in participants:
                name = participant.getSpecies()
                if name.startswith(("ag_", "ig_")):
                    if not participant.getConstant() or participant.isSetStoichiometryMath():
                        raise ValueError("Dynamic promoter stoichiometry cannot establish a conserved pool.")
                    net[name[3:]] = net.get(name[3:], 0) + sign * participant.getStoichiometry()
        if any(value != 0 for value in net.values()):
            raise ValueError("Promoter conservation is not established by the native stoichiometry.")
    return AmountCoordinates(species_ids, compartments, volumes, initial_concentrations,
                             mrna_ids, promoter_conservation_verified=True)


class AmountRHS:
    """Evaluate q'=D*f(t,D^-1*q) using the unchanged native derivative engine."""

    def __init__(self, native_rhs, coordinates: AmountCoordinates):
        if tuple(native_rhs.species) != coordinates.species:
            raise ValueError("Coordinate/native state orders differ.")
        self.native = native_rhs
        self.coordinates = coordinates
        self.species = coordinates.species
        self.sparsity = native_rhs.sparsity
        self.initial_state = coordinates.encode(native_rhs.initial_state)

    def __call__(self, time_seconds, state):
        concentrations = self.coordinates.decode(state)
        if concentrations.ndim != 1 or not np.isfinite(time_seconds):
            raise ValueError("Native RHS requires one finite state vector and finite time.")
        return self.coordinates.encode(self.native(time_seconds, concentrations))

    def native_reaction_extents(self, time_seconds, state):
        """Return unchanged native numeric extents; apply no universal physical-unit claim."""
        self(time_seconds, state)
        extents = np.asarray(self.native.roadrunner.model.getReactionRates(), dtype=float).copy()
        if not np.all(np.isfinite(extents)):
            raise ValueError("Native reaction extents are nonfinite.")
        return extents
