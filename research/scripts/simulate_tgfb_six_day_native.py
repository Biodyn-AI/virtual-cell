"""Native RNA, protein and metabolic predictions during sustained TGFβ treatment in growth medium."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import libsbml
import numpy as np

from calibrate_mcf10a_ndpk import calibrated_parameters
from fit_erk_rna_response import background, solve
from forecast_tgfb_sustained_rna import FREEZE
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from simulate_egfr_kinase_block import protein_weights
from simulate_mcf10a_gefitinib import finite, funded, restart_ledger
from simulate_mcf10a_tgfb_response import transcription_model, DRIVER, VALIDATED_MEDIUM
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

CLOCKS = [0, 720, 1440, 2880, 4320, 5760, 7200, 8640]
WEIGHTS = RESULTS/"rna_study_reliability_frozen.json"
CONSENSUS = RESULTS / "tgfb_lab_consensus_fit.json.gz"
CONSENSUS_SEAL = "721cd7893bd426c6f5cb6304842211e426f1c706c67c67e2ee9fd82beee9a5e2"
AUGMENTED = RESULTS / "tgfb_rna_amplitude_forecast.json.gz"
AUGMENTED_SEAL = "8030e79bc753c304f8127348cb068aec043b7df906c2ac27c2603023417f96c4"
EMT_DRIVER = "effective_EMT_MYC_exposure"
EMT_SOURCE = RESULTS / "lyon_emt_state_forecast.json.gz"
EMT_SEAL = "c79a5e6f74b9510018170e118715c64ed5d767c42ab73b2b838a9b0991804a02"


def add_emt_myc(xml, birth_id, slope, daily_state):
    """Encode the interpolated donor input inside the SBML so its exported reaction is directly executable."""
    require(len(daily_state) == 5 and np.isfinite(daily_state).all() and min(daily_state) >= 0
            and np.isfinite(slope) and slope < 0, "Invalid signed MYC donor law")
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    require(model.getTimeUnits() == "second" and model.getElementBySId(EMT_DRIVER) is None, "Invalid EMT model or duplicate driver")
    reaction = model.getReaction(birth_id)
    require(reaction is not None and reaction.getNumProducts() == 1 and reaction.getProduct(0).getSpecies() == "m_MYC",
            "EMT production must modify the physical MYC RNA birth reaction")
    driver = model.createParameter()
    driver.setId(EMT_DRIVER)
    driver.setUnits("dimensionless")
    driver.setValue(0.)
    driver.setConstant(True)
    states = [0., *daily_state]
    segments = []
    for i, high in enumerate(daily_state):
        low = states[i]
        segments.extend([f"({low} + ({high-low}) * (time / (86400 second) - {i}))",
                         f"time < ({(i+1)*86400} second)"])
    state = f"piecewise({', '.join(segments + [str(states[-1])])})"
    law = reaction.getKineticLaw()
    parent = libsbml.formulaToL3String(law.getMath())
    formula = libsbml.parseL3Formula(f"({parent}) * 2^(({slope}) * {EMT_DRIVER} * {state})")
    require(formula is not None and law.setMath(formula) == libsbml.LIBSBML_OPERATION_SUCCESS,"Could not encode EMT input")
    return libsbml.writeSBMLToString(document)



def weighted_production(gain, weight):
    require(-.95 <= gain <= 3 and weight in (0.,.5,1.), "Invalid physical production gain or reliability")
    return (1.+gain)**weight-1.


def augmented_birth_gains(parent):
    from forecast_tgfb_rna_amplitude import birth_gain
    require(sha(AUGMENTED) == AUGMENTED_SEAL, "Changed thirteen-study RNA forecast")
    added = read_json(AUGMENTED)["by_Grenoble_pM"]["160"]["new_donor_log_multipliers"]
    existing = parent["per_lab_log_multiplier"]
    require(added.keys() == existing.keys(), "Thirteen-study gene panel changed")
    # Each physical study contributes at most one estimate for a gene.
    return {gene:birth_gain([*values.values(), *added[gene].values()], zeros=2)
            for gene,values in existing.items()}


def native_model(profile, *, myc_emt=False, production_gains=None):
    require(sha(WEIGHTS) == "b505945eca83c199691c3d523eb29aecb7aaef21cf1a51a77fb74012bbdc19b6" and
            sha(FREEZE) == "45610ccccb3065bf9e289c0b2a47c0eabc94bfe44863ef3c61be5da6474f5848",
            "Sustained donor coefficients or study weights changed")
    require(profile in ("full","weighted","consensus","augmented"), "Unsupported sustained response")
    donor = read_json(FREEZE)
    weights = read_json(WEIGHTS)["weights"]
    require(set(donor["gains"]) == set(weights)|{"MYC"}, "Mismatched gene identities")
    roster = {g:{"gain":weighted_production(v, weights.get(g,1.) if profile == "weighted" else 1.)} for g,v in donor["gains"].items()}
    if profile in ("consensus","augmented"):
        require(sha(CONSENSUS) == CONSENSUS_SEAL, "Changed cross-laboratory coefficients")
        parent_fit = read_json(CONSENSUS)
        gains = augmented_birth_gains(parent_fit) if profile == "augmented" else parent_fit["gains"]
        if production_gains is not None:
            require(profile == "augmented" and production_gains.keys() == gains.keys(),
                    "A held-study replacement must cover the complete augmented panel")
            gains = production_gains
        require(set(gains) == set(roster)-{"MYC"}, "Changed consensus targets")
        # The independent MYC clock keeps its existing production law.
        roster.update({gene:{"gain":gain} for gene,gain in gains.items()})
    elif production_gains is not None:
        raise ValueError("Study-omitted gains require the augmented expression profile")
    base = background()
    parent,_ = build_research_profile(base,"flat90-pol2",RESULTS)
    xml, births = transcription_model(parent,roster)
    if myc_emt:
        require(profile in ("weighted","consensus","augmented") and sha(EMT_SOURCE) == EMT_SEAL, "Wrong parent profile or changed EMT donor")
        source = read_json(EMT_SOURCE)
        xml = add_emt_myc(xml,births["MYC"],source["slopes"]["MYC"],source["clock_state"])
    return base,xml,births,roster


def simulation_clocks(days):
    require(days in (6,8,14), "Unregistered simulation horizon")
    return [*CLOCKS, *range(7*1440,(days+1)*1440,1440)]


def riken_exposure(dose):
    path = RESULTS/"tgfb_riken_dose_forecast.json.gz"
    require(sha(path) == "a236eefd9f05b13e8528c2eaea819c900d3040734e1adaea534ec8789454d5ad",
            "Changed receptor-dose transfer")
    gates = {float(d):value for d,value in read_json(path)["gate"].items()}
    require(dose in gates and dose > 0, "Unregistered RIKEN treatment dose")
    return gates[dose]


def simulate(profile, grade, *, myc_emt=False, days=6, dose_pm=None):
    clocks = simulation_clocks(days)
    require(dose_pm is None or profile in ("consensus","augmented"), "Dose gate requires the matched consensus profile")
    gate = 1. if dose_pm is None else riken_exposure(dose_pm)
    base,xml,births,roster = native_model(profile,myc_emt=myc_emt)
    medium = {name:VALIDATED_MEDIUM.get(name,0.) for name in LIGANDS}
    cell = ConcentrationRHS(xml,medium)
    document = libsbml.readSBMLFromString(xml)
    proteins,_ = protein_weights(document.getModel(),cell.species)
    ledger,ledger_sha = finite.load_reference_ledger()
    laws,refs,lengths,initial = finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    parameters,activity = calibrated_parameters(100000,laws["DUSP6"]["source_volume_L"])
    tolerance = 1e-9 if grade == "tight" else 1e-8
    conditioned = solve(cell,cell.initial_state,[0,1440],tolerance,dense=True)
    prep,audit = funded(conditioned,cell.species,laws,lengths,initial[grade],grade,[0,1440],parameters=parameters,
                        bounded_numeric_jacobian=True)
    arms = {}
    for exposure in (0,1):
        cell.roadrunner[DRIVER] = exposure*gate
        if myc_emt:
            cell.roadrunner[EMT_DRIVER] = exposure*gate
        signal = solve(cell,conditioned.y[:,-1],clocks,tolerance,dense=True)
        states,diagnostics = funded(signal,cell.species,laws,lengths,restart_ledger(prep[:,-1]),grade,clocks,
                                    parameters=parameters,maximum_minutes=clocks[-1],stop_at_ntp_reserve=True)
        rna = {g:signal.y[cell.species.index("m_"+g)].tolist() for g in roster}
        require(min(min(v) for v in rna.values()) > 0 and states.min() >= 0, "Nonphysical stock")
        arms[str(exposure)] = dict(rna_nM=rna,protein_nmol={g:(w@signal.y).tolist() for g,w in proteins.items()},
                                   metabolic_states=states.T.tolist(),audit=diagnostics)
    relative = {g:np.log2(np.asarray(arms["1"]["rna_nM"][g])/arms["0"]["rna_nM"][g]).tolist() for g in roster}
    extra = {"consensus_sha256":CONSENSUS_SEAL} if profile in ("consensus","augmented") else {}
    if profile == "augmented":
        extra["amplitude_forecast_sha256"] = AUGMENTED_SEAL
    if dose_pm is not None:
        extra["RIKEN_exposure"] = dict(pM=dose_pm, fraction=gate)
    if myc_emt:
        source = read_json(EMT_SOURCE)
        extra["MYC_EMT"] = dict(source_sha256=EMT_SEAL,slope=source["slopes"]["MYC"],clock_state=source["clock_state"],
                               exposed_input=EMT_DRIVER,parent="weighted")
    return dict(**extra,profile=profile,grade=grade,minutes=clocks,medium_nM=medium,preparation_minutes=1440,ndpk=activity,
                native_births=births,native_gains={g:r["gain"] for g,r in roster.items()},sbml_sha256=sha256(xml.encode()).hexdigest(),
                native_states=len(cell.species),state_names=[*finite.NAMES[:28],*[g+"_meter" for g in lengths]],
                chain_costs={g:r["per_chain"] for g,r in refs.items()},arms=arms,rna_log2=relative,prepared_audit=audit,
                ledger_sha256=ledger_sha,donor_sha256=sha(FREEZE),weight_sha256=sha(WEIGHTS))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--profile",choices=["full","weighted","consensus","augmented"],required=True)
    cmd.add_argument("--grade",choices=["standard","tight"],default="tight")
    cmd.add_argument("--myc-emt",action="store_true",help="Drive native MYC production with the frozen EMT time course")
    cmd.add_argument("--days",type=int,choices=(6,8,14),default=6)
    cmd.add_argument("--dose-pm",type=float,help="Use the sealed RIKEN receptor dose gate with the consensus profile")
    cmd.add_argument("--export",type=Path)
    args = cmd.parse_args()
    if args.export:
        require(args.dose_pm is None, "The SBML exposure is set at run time; export the common undosed model")
        _,xml,_,_ = native_model(args.profile,myc_emt=args.myc_emt)
        payload = gzip.compress(xml.encode(),mtime=0)
        require(not args.export.exists() or args.export.read_bytes() == payload,"Conflicting export")
        args.export.write_bytes(payload)
        print(sha256(xml.encode()).hexdigest())
    else:
        label = {6:"six_day",8:"eight_day",14:"fourteen_day"}[args.days]
        profile = args.profile + ("_emt_myc" if args.myc_emt else "")
        if args.dose_pm is not None:
            profile += f"_{args.dose_pm:g}pM"
        save(RESULTS/f"tgfb_{label}_native_{profile}_{args.grade}.json.gz",
             simulate(args.profile,args.grade,myc_emt=args.myc_emt,days=args.days,dose_pm=args.dose_pm))
