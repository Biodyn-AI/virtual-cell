"""Freeze nuclear MYC and pERK for Ram's registered MCF10A fixation schedules."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

DOSES = [0., .01, .03164, .1, .3164, 1., 3.164, 10., 31.64]
RESIDUALS = [1., .1, .5, 0.]
ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'docs/RAM_NUCLEAR_MYC_CHALLENGE.md'
SEAL = '4803ce356f33400f43cdd3df417d88187b4a772085d08de51de101c2a9f9be34'


def parse_treatment(label):
    if label == 'PD100nM':
        return None
    delayed = re.fullmatch(r'EGF (1\.5|6)h before fix([.\d]+)ng/ml',label)
    if delayed and float(delayed[2]) in DOSES[1:]:
        return float(delayed[2]), float(delayed[1]), 0.
    standard = re.fullmatch(r'(Imaging Media|EGF([.\d]+)ng/ml)(?:PD ([124]) ?h before fix100nM)?',label)
    if standard and float(standard[2] or '0') in DOSES:
        return float(standard[2] or '0'), 16., float(standard[3] or '0')
    raise ValueError('Unregistered treatment '+label)


def timing(egf_hours, pd_hours, standard_clock):
    # Delay EGF while holding the experiment-wide time from wash to fixation fixed.
    exposure = standard_clock if egf_hours == 16 else egf_hours
    if not 0 <= pd_hours < exposure <= 20:
        raise ValueError('Invalid incubation schedule')
    return tuple(round(60*h, 8) for h in (20-exposure, exposure-pd_hours, pd_hours))


def forecast(arm,tol):
    import libsbml
    from fit_erk_rna_response import background,solve
    from forecast_myc_erk_synthesis import calibration,edit
    from forecast_benary_single_cell import kinase_targets
    from score_flat90_transfer import RESULTS,read_json,require,sha
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    require(sha(RESULTS/'myc_erk_synthesis_external_seal.json.gz')==SEAL,'MYC donor lock changed')
    xml,_ = build_research_profile(background(),'flat90-pol2',RESULTS)
    if arm != 'parent':
        pivot,weight,_ = calibration()
        xml = edit(xml,pivot,weight*(1 if arm=='full' else .5))
        registered = read_json(RESULTS/f'myc_erk_synthesis_{arm}_tight.json.gz')['sbml_sha256']
    else:
        registered = read_json(RESULTS/'lincs_mek_kinase_forecast_tight.json.gz')['model_sha256']
    require(sha256(xml.encode()).hexdigest()==registered,'Different registered cell model')
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    pools = ['cMyc','ppERKnuc','m_MYC']
    require([model.getSpecies(p).getCompartment() for p in pools]==['Nucleus','Nucleus','Cytoplasm'],'Pool compartments changed')
    rates = kinase_targets(model)['MEK']
    rhs = ConcentrationRHS(xml,{n:{'E':20/6.2,'INS':1722.}.get(n,0.) for n in LIGANDS})
    ids = [rhs.species.index(p) for p in pools]
    def amounts(state):
        values = {g:float(state[i]) for g,i in zip(pools,ids)}
        require(values['cMyc']>0 and values['m_MYC']>0 and values['ppERKnuc']>=-1e-12,
                'Invalid molecular forecast '+str(values))
        return values
    def set_activity(level):
        for parameter,original in rates.values():
            rhs.roadrunner[parameter]=original*level

    washed = solve(rhs,rhs.initial_state,[0,960],tol).y[:,-1].copy()
    for ligand in LIGANDS:
        washed[rhs.species.index(ligand)]=0.
    clock_grid = sorted({timing(exposure,0,clock)[0] for exposure in [1.5,6,16] for clock in [15.9,16,16.1]}|{1200})
    unexposed = solve(rhs,washed,[0,*clock_grid],tol).y
    prep = dict(zip([0,*clock_grid],unexposed.T))
    predictions = []
    for clock in (16.,15.9,16.1):
        for dose in (DOSES if clock==16 else [10.]):
            for exposure in ([16.,1.5,6.] if clock==16 and dose else [16.]):
                pre,after,_ = timing(exposure,0,clock)
                set_activity(1.)
                state = add_ligand_bolus(rhs.species,prep[pre],'E',dose/6.2)
                intervals = [1.,2.,4.] if exposure==16 else []
                times = sorted({0,after,*[after-60*h for h in intervals]})
                baseline = dict(zip(times,solve(rhs,state,times,tol).y.T))
                predictions.append(dict(clock=clock,ng_ml=dose,egf_hours=exposure,pd_hours=0.,residual=1.,nM=amounts(baseline[after])))
                for hours in intervals:
                    for level in RESIDUALS[1:]:
                        set_activity(level)
                        endpoint = solve(rhs,baseline[after-60*hours],[0,60*hours],tol).y[:,-1]
                        predictions.append(dict(clock=clock,ng_ml=dose,egf_hours=exposure,pd_hours=hours,residual=level,nM=amounts(endpoint)))
    return dict(arm=arm, xml_sha256=registered, tolerance=tol, central_clock_h=16, nominal_growth_h=16, wash_to_fix_h=20,
                donor_sha256=SEAL,plan_sha256=sha(PLAN),runner_sha256=sha(Path(__file__)), predictions=predictions)


if __name__=='__main__':
    from score_flat90_transfer import RESULTS,save
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm',choices=['parent','full','half'])
    cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    output=RESULTS/f'ram_nuclear_{args.arm}{"_tight" if args.tight else ""}.json.gz'
    save(output,forecast(args.arm,1e-9 if args.tight else 1e-7))
