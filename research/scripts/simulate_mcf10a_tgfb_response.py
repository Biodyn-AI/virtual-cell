"""Run the published SMAD signal through native MCF10A transcription and nine finite protein costs."""
import argparse
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from forecast_tgfb_rna_delay import delayed_activity
from forecast_tgfb_smad_rna import smad_signals
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import DELAY, DELAY_SHA
from score_tgfb_smad_rna import SEALED, SEAL
from simulate_egfr_kinase_block import protein_weights
from simulate_mcf10a_gefitinib import finite, funded, restart_ledger
from simulate_mcf10a_pi3k_response import validate_sampling
from vhcell.erk_rna_response import transcription_map
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

DRIVER = "effective_nuclear_SMAD_input"
VALIDATED_MEDIUM = {"E": 3.12, "INS": 1722.}


def signal_profile(donor, dose, delay_minutes):
    key = str(float(dose))
    require(key in donor["ratios"] and delay_minutes >= 0, "Missing frozen SMAD dose or invalid delay")
    signal = np.asarray(donor["ratios"][key]) - donor["ratios"]["0.0"]
    return delayed_activity(np.clip(signal / donor["donor_max_excess"], 0, 1), delay_minutes, donor["step_minutes"])


def transcription_model(parent, roster):
    doc = libsbml.readSBMLFromString(parent)
    model = doc.getModel()
    require(model.getElementBySId(DRIVER) is None, "Duplicate SMAD driver")
    driver = model.createParameter()
    driver.setId(DRIVER)
    driver.setUnits("dimensionless")
    driver.setValue(0.)
    driver.setConstant(True)
    mapping = transcription_map(ElementTree.fromstring(parent), set(roster))
    edited = {}
    for gene, row in sorted(roster.items()):
        gain = row["gain"]
        require(-.95 <= gain <= 3, "Out-of-range donor gain")
        if gain == 0:
            continue
        birth = model.getReaction(mapping[gene][0])
        require(birth.getNumProducts() == 1 and birth.getProduct(0).getSpecies() == "m_" + gene,
                "Expected the physical RNA production reaction")
        law = birth.getKineticLaw()
        original = libsbml.formulaToL3String(law.getMath())
        require(law.setMath(libsbml.parseL3Formula(f"({original})*(1+({gain})*{DRIVER})")) ==
                libsbml.LIBSBML_OPERATION_SUCCESS, "Failed to set gene production")
        edited[gene] = birth.getId()
    return libsbml.writeSBMLToString(doc), edited


class SmadDrivenCell(ConcentrationRHS):
    """Pass the upstream SMAD output to the native cell at every derivative and Jacobian evaluation."""
    def set_signal(self, profile, step_minutes):
        self.signal = profile
        self.sample_seconds = np.arange(len(profile)) * (60 * step_minutes)

    def __call__(self, seconds, amounts):
        self.roadrunner[DRIVER] = float(np.interp(seconds, self.sample_seconds, self.signal))
        return super().__call__(seconds, amounts)


def experiment_arms(doses, withdrawal):
    concentrations = list(dict.fromkeys([0., *doses]))
    if withdrawal:
        return [(f"EGF_{egf:g}_TGFB_{tgfb:g}", egf, tgfb) for egf in (0., 1.56) for tgfb in concentrations]
    return [(str(tgfb), 0., tgfb) for tgfb in concentrations]


def merged_proteins(native, additional, model, species):
    if additional is None:
        return native
    selected = dict(native)
    for gene, vector in additional(model, species).items():
        require(len(vector) == len(species) and np.all(np.isfinite(vector)) and np.min(vector) >= 0 and np.any(vector > 0),
                "Invalid total-protein amount observer")
        require(gene not in native or np.array_equal(native[gene], vector), "Conflicting protein observable " + gene)
        selected[gene] = vector
    return selected


def transcription_roster(roster, variant, myc_repression):
    if not myc_repression:
        return roster
    from forecast_tgfb_myc_repression import FIT
    require(sha(FIT) == "ad89bd97f7aa991d6fa0764fcddf92428a8da2021c7e9251a4a3c45109e125d9",
            "Changed MYC-specific TGFβ donor")
    gain = read_json(FIT)["variants"]["native"][variant]["gain"]
    require("MYC" not in roster and -.95 <= gain <= 0, "Invalid additional MYC response law")
    return {**roster, "MYC": {"gain": gain}}


def coexposure_inputs(variant, doses, withdrawal, myc_repression):
    from forecast_tgfb_egf_production import FORECAST, effective_signal
    require(list(doses) == [500.] and withdrawal and not myc_repression,
            "The conditional program requires 18-hour withdrawal followed by 500 pM TGFβ with EGF")
    require(sha(FORECAST) == "b323667fed84e700b9a9c6672ee63576f69d00c394669d2698a3ffca17161f75",
            "Conditional RNA forecasts changed")
    frozen = read_json(FORECAST)
    mode = variant.removeprefix("coexposure-")
    return frozen["programs"][mode], effective_signal(np.asarray(frozen["instantaneous_signal"]), mode)


def positive_funding_times(grid, ntp, minutes):
    require(ntp[0] > 0 and np.isfinite(ntp).all() and np.all(np.diff(ntp) <= 1e-14),
            "Closed nucleotide pool must decrease monotonically")
    exhausted = np.flatnonzero(ntp <= 0.)
    if not len(exhausted):
        return list(minutes), None
    first = exhausted[0]
    last = float(grid[first-1])
    require(last > 0, "NTP exhausted in the first accounting interval")
    return sorted({t for t in minutes if t <= last} | {last}), [last, float(grid[first])]


def coexposure_funding_clock(signal, species, laws, lengths, initial, minutes):
    from vhcell.ieg_translation_demand import chain_cost, integrate_births
    require(finite.core.nominal_parameters()["NDPK_Vmax"] == 0, "Nucleotide replenishment invalidates the closed-pool bound")
    grid = np.union1d(np.arange(0., minutes[-1], 5.), minutes)
    meters = integrate_births(signal.sol, species, laws, grid*60., 6)
    volume = laws["DUSP6"]["source_volume_L"]
    demand = sum(meters[g]*chain_cost(n)["GTP_to_GDP"] for g,n in lengths.items())/volume
    ntp = initial[finite.NAMES.index("NTP")] - demand
    times, bound = positive_funding_times(grid, ntp, minutes)
    return times, dict(exhaustion_minutes=bound, planned_minutes=list(minutes), metabolic_minutes=times,
                       initial_ntp_M=float(ntp[0]), final_requested_demand_M=float(demand[-1]),
                       final_requested_shortfall_M=max(0., float(-ntp[-1])),
                       expected_remaining_M=ntp[np.searchsorted(grid,times)].tolist())


def simulate(doses, minutes, variant, grade, withdrawal=False, archive=None, extra_protein_weights=None,
             myc_repression=False, ndpk_sites=0):
    coexposure = variant in ("coexposure-direct", "coexposure-persistent")
    require(ndpk_sites in (0, 1000, 10000, 100000, 1000000) and (not ndpk_sites or coexposure), "Unregistered NDP kinase sensitivity")
    validate_sampling(minutes, maximum_minutes=2880 if coexposure else 1440)
    require(sha(SEALED) == SEAL and sha(DELAY) == DELAY_SHA, "Changed signaling or donor calibration")
    require(doses and len(set(doses)) == len(doses) and set(doses) <= {0., 2.5, 100., 200., 400., 500.}, "Unsupported dose grid")
    donor = read_json(SEALED)
    if 500. in doses and not coexposure:
        require(archive is not None, "500 pM requires the original Strasen COMBINE archive")
        extension = smad_signals(archive, donor["step_minutes"], (0., 100., 400., 500.))
        for reference in (0., 100., 400.):
            require(np.allclose(extension[reference], donor["ratios"][str(reference)], rtol=1e-8, atol=1e-10),
                    "Extended dose failed the original signal replay")
        donor["ratios"]["500.0"] = extension[500.].tolist()
    delay = read_json(DELAY)["variants"]["delay"]["delay_half_minutes"] if variant == "delayed" else 0
    require(variant in ("direct", "delayed") or coexposure, "Unknown RNA profile")
    base = background()
    parent, _ = build_research_profile(base, "flat90-pol2", RESULTS)
    if coexposure:
        program, coexposure_signal = coexposure_inputs(variant, doses, withdrawal, myc_repression)
        roster = program["genes"]
    else:
        roster = transcription_roster(donor["genes"], variant, myc_repression)
    xml, edited = transcription_model(parent, roster)
    sig = sha256(xml.encode()).hexdigest()
    if coexposure:
        require(sig == program["sbml_sha256"] and edited == program["edited_births"], "Changed production law")
    ledger, ledger_sha = finite.load_reference_ledger()
    laws, references, lengths, initials = finite.funding_inputs(xml, ledger, reference_sbml=base, expanded=True)
    parameters = None
    if ndpk_sites:
        from calibrate_mcf10a_ndpk import calibrated_parameters
        parameters, ndpk = calibrated_parameters(ndpk_sites, laws["DUSP6"]["source_volume_L"])
    medium = {} if withdrawal else VALIDATED_MEDIUM
    conditioning_minutes = 1080 if withdrawal else 1440
    cell = SmadDrivenCell(xml, {g: medium.get(g, 0.) for g in LIGANDS})
    doc = libsbml.readSBMLFromString(xml)
    weights, _ = protein_weights(doc.getModel(), cell.species)
    weights = merged_proteins(weights, extra_protein_weights, doc.getModel(), cell.species)
    genes = [*donor["genes"], "MYC", "FOS", "DUSP6"]
    indices = [cell.species.index("m_" + g) for g in genes]
    tolerance = 1e-9 if grade == "tight" else 1e-8
    cell.set_signal(signal_profile(donor, 0., delay), donor["step_minutes"])
    conditioned = solve(cell, cell.initial_state, [0, conditioning_minutes], tolerance, dense=True)
    resources, initial_audit = funded(conditioned, cell.species, laws, lengths, initials[grade], grade, [0, conditioning_minutes],
                                      parameters=parameters, bounded_numeric_jacobian=bool(ndpk_sites))
    if ndpk_sites:
        initial_audit["ndpk"] = ndpk
    carried = restart_ledger(resources[:, -1])
    arms = {}
    for label, egf, dose in experiment_arms(doses, withdrawal):
        if coexposure and dose and not egf:
            continue  # This calibration measured TGFβ only on the EGF background.
        profile = coexposure_signal if coexposure and dose else signal_profile(donor, dose, delay)
        cell.set_signal(profile, donor["step_minutes"])
        initial = conditioned.y[:, -1].copy()
        if egf:
            initial = add_ligand_bolus(cell.species, initial, "E", egf)
        signal = solve(cell, initial, minutes, tolerance, dense=True)
        # Strong direct MYC repression after withdrawal makes adaptive finite differences
        # probe negative NTP during a Jacobian estimate. Use the existing bounded stencil.
        bounded = coexposure or (myc_repression and withdrawal and variant == "direct")
        funding_minutes = minutes
        if coexposure and not ndpk_sites:
            funding_minutes, horizon = coexposure_funding_clock(signal, cell.species, laws, lengths, carried, minutes)
        pools, audit = funded(signal, cell.species, laws, lengths, carried, grade, funding_minutes,
                              bounded_numeric_jacobian=bounded, maximum_minutes=2880 if coexposure else 1440,
                              parameters=parameters, stop_at_ntp_reserve=bool(ndpk_sites))
        if coexposure and not ndpk_sites:
            require(np.allclose(pools[finite.NAMES.index("NTP")], horizon["expected_remaining_M"], atol=2e-9, rtol=1e-5),
                    "Finite NTP disagrees with integrated translation costs")
            audit["funding_horizon"] = horizon
        if ndpk_sites:
            audit["ndpk"] = ndpk
        if bounded:
            audit["bounded_numeric_jacobian"] = True
        rna = signal.y[indices]
        require(rna.min() > 0 and pools.min() >= 0, "Nonphysical RNA or metabolic stock")
        if dose == 0. and egf == 0.:
            vehicle = rna.copy()
        arms[label] = dict(rna_nM=dict(zip(genes, rna.tolist())), log2_vs_vehicle=dict(zip(genes, np.log2(rna/vehicle).tolist())),
                              log2_vs_own_0h=dict(zip(genes, np.log2(rna/rna[:, :1]).tolist())),
                              protein_nmol={g: (w @ signal.y).tolist() for g, w in weights.items()},
                              metabolic_states=pools.T.tolist(), audit=audit)
    return dict(variant=variant, delay_half_minutes=delay, grade=grade, minutes=minutes, medium_nM=medium,
                conditioning_minutes=conditioning_minutes, sbml_sha256=sig, signaling_sha256=SEAL, delay_sha256=DELAY_SHA,
                ledger_sha256=ledger_sha, native_births=edited, arms=arms, prepared_audit=initial_audit,
                state_names=[*finite.NAMES[:28], *[g+"_meter" for g in lengths]],
                chain_costs={g: v["per_chain"] for g, v in references.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dose-pm", type=float, nargs="+", required=True)
    cli.add_argument("--minutes", type=float, nargs="+", default=[0., 90., 180., 240., 360., 720., 1440.])
    cli.add_argument("--variant", choices=["direct", "delayed", "coexposure-direct", "coexposure-persistent"], required=True)
    cli.add_argument("--grade", choices=["standard", "tight"], default="standard")
    cli.add_argument("--withdrawal-combination", action="store_true", help="Condition 18 hours without EGF/insulin, then apply paired EGF and TGFβ exposures")
    cli.add_argument("--smad-archive", type=Path, help="Original Strasen Figure 4C–H COMBINE archive, needed for 500 pM")
    cli.add_argument("--myc-repression", action="store_true", help="Add MYC repression learned on the Hartmann RNA donor")
    cli.add_argument("--ndpk-sites", type=int, choices=[0,1000,10000,100000,1000000], default=0,
                     help="Equivalent active human NDP kinase B sites for the coexposure resource sensitivity")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    save(args.output, simulate(args.dose_pm, args.minutes, args.variant, args.grade, args.withdrawal_combination, args.smad_archive,
                                myc_repression=args.myc_repression, ndpk_sites=args.ndpk_sites))
