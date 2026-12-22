"""Register gene-specific sentinel outputs in the previously frozen LJP006 MEK simulations."""
import argparse
from hashlib import sha256
from math import log2
from pathlib import Path
from freeze_lincs_mek_inhibitors import ROOT
from review_lincs_level3 import read_archive
from score_lincs_mek_challenge import STANDARD,TIGHT

GENES={'FOS':'2353','DUSP6':'1848','JUN':'3725','EGR1':'1958','DUSP4':'1846','FOSL1':'8061','MYC':'4609'}
NATIVE=['FOS','DUSP6','JUN','MYC']
PLAN=ROOT/'docs/LINCS_ERK_SENTINEL_PLAN.md'


def forecast(tight):
    import libsbml
    from forecast_benary_single_cell import kinase_targets
    from simulate_egfr_kinase_block import background,solve,build_research_profile,ConcentrationRHS
    source='lincs_mek_kinase_forecast'+('_tight' if tight else '')+'.json.gz'
    registration,digest=read_archive(ROOT/'results'/source,TIGHT if tight else STANDARD)
    xml,_=build_research_profile(background(),'flat90-pol2',ROOT/'results')
    document=libsbml.readSBMLFromString(xml)
    targets=kinase_targets(document.getModel())['MEK']
    if sha256(xml.encode()).hexdigest()!=registration['model_sha256'] or {k:list(v) for k,v in targets.items()}!=registration['catalytic_sites']:
        raise ValueError('Different native cell or MEK chemistry')
    rhs=ConcentrationRHS(xml,registration['medium_nM'])
    times=registration['minutes']
    tol=registration['rtol']
    prepared=solve(rhs,rhs.initial_state,[0,60*registration['conditioning_h']],tol).y[:,-1]
    indices={g:rhs.species.index('m_'+g) for g in NATIVE}
    if any('m_'+g in rhs.species for g in GENES if g not in NATIVE):
        raise ValueError('Changed observational sentinel classification')
    contrasts={}
    vehicle=None
    largest=0.
    for level in registration['residuals']:
        for parameter,baseline in targets.values():
            rhs.roadrunner[parameter]=baseline*level
        y=solve(rhs,prepared.copy(),times,tol).y
        if level==1.:
            vehicle=y.copy()
        curves={g:[log2(a/b) for a,b in zip(y[i],vehicle[i])] for g,i in indices.items()}
        previous=registration['by_activity'][str(level)]['rna_log2_vs_vehicle']['MYC']
        largest=max(largest,max(abs(a-b) for a,b in zip(curves['MYC'],previous)))
        contrasts[str(level)]=curves
    if largest>1e-8:
        raise ValueError('Previously signed MYC readout did not reproduce')
    return dict(registration_sha256=digest,gene_to_entrez=GENES,native=NATIVE,minutes=times,
                max_original_MYC_error=largest,plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                log2_vs_vehicle=contrasts,model_sha256=registration['model_sha256'])


if __name__=='__main__':
    from score_flat90_transfer import RESULTS,save
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    save(RESULTS/('lincs_erk_sentinels'+('_tight' if args.tight else '')+'.json.gz'),forecast(args.tight))
