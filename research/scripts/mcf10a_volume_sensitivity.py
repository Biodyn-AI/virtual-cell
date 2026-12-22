"""Conditional amount re-expression at fixed saved concentrations, no solver."""
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
NA=6.02214076e23
SOURCE='data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
FORECAST='results/egf_glycolysis_prediction.json'
REVISED='results/dusp6_feedback.json'
PINS={SOURCE:'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
      FORECAST:'ad6ab223cab43d3f4ad0354c0da33e7041969358c1014366ec2859158d6cf37e',
      REVISED:'32851ac871c9ad14379d3e1f2ab5cf1f037376194437f4a55fa14468f50d3176'}


def need(value):
    if not value:raise ValueError('Positive finite volume and nonnegative amount required')


def molecule_equivalents(concentration_nM,total_pL,cytoplasmic_fraction):
    need(all(type(x) in (int,float) and math.isfinite(x) for x in
             [concentration_nM,total_pL,cytoplasmic_fraction]) and concentration_nM>=0
         and total_pL>0 and 0<cytoplasmic_fraction<=1)
    return concentration_nM*1e-9*(total_pL*cytoplasmic_fraction*1e-12)*NA


def rescale_amount(amount_mol,old_total_pL,new_total_pL):
    need(all(type(x) in (int,float) and math.isfinite(x) for x in
             [amount_mol,old_total_pL,new_total_pL]) and amount_mol>=0 and min(old_total_pL,new_total_pL)>0)
    return amount_mol*(new_total_pL/old_total_pL)


def meter24(record,case,revised):
    """Different saved envelopes have different row clocks, both explicit."""
    names=record['metabolic_state_names'] if revised else record['state_names']
    units=record['metabolic_state_units'] if revised else record['state_units']
    clock=record['metabolic_times_minutes'] if revised else case['hours']
    rows=case['metabolic_states'] if revised else case['states']
    need(len(names)==len(units)==29 and names[28]=='protein_birth_meter' and units[28]=='mol'
         and len(rows)==len(clock) and clock.count(1440 if revised else 24)==1
         and all(len(row)==29 for row in rows))
    value=rows[clock.index(1440 if revised else 24)][28]
    need(type(value) in (int,float) and math.isfinite(value) and value>=0)
    return value


def main():
    blobs={p:(ROOT/p).read_bytes() for p in PINS}
    for path,expected in PINS.items():need(hashlib.sha256(blobs[path]).hexdigest()==expected)
    xml=ET.fromstring(blobs[SOURCE]);forecast=json.loads(blobs[FORECAST]);need(forecast['passed'])
    compartments={e.get('id'):float(e.get('size')) for e in xml.iterfind('.//{*}compartment')}
    species={e.get('id'):e for e in xml.iterfind('.//{*}species')}
    need(compartments['Cytoplasm']==5.25e-12)
    old,mean,sd,fraction=7.,3.07,.17,.75
    concentrations={name:float(species[name].get('initialConcentration')) for name in
                    ['m_DUSP6','MKP3','pERK_MKP3','ppERK_MKP3']}
    need(all(species[n].get('compartment')=='Cytoplasm' for n in concentrations))
    concentrations['reported_three_state_MKP3_pool']=sum(concentrations[n] for n in
                                                        ['MKP3','pERK_MKP3','ppERK_MKP3'])
    initial={}
    for name,c in concentrations.items():
        initial[name]=dict(concentration_nM=c,nominal_molecules=molecule_equivalents(c,old,fraction),
            empirical_mean_molecules=molecule_equivalents(c,mean,fraction),
            volume_mean_plus_minus_SD_molecules=[molecule_equivalents(c,v,fraction) for v in [mean-sd,mean+sd]])
    chains=[]
    revised=json.loads(blobs[REVISED])
    for model,record in [('original_native',forecast),('revised_feedback',revised)]:
        for case in record['cases']:
            if case['dose_nM'] not in [0.,1.56]:continue
            amount=meter24(record,case,model=='revised_feedback')
            grade=case['precision'] if model=='original_native' else 'tight'
            if model=='revised_feedback':
                need(all(0<=v<=1 for v in case['standard_tight_scaled_metabolic_errors']))
            chains.append(dict(model=model,dose_nM=case['dose_nM'],precision=grade,hours=24,
                nominal_mol=amount,nominal_chain_equivalents=amount*NA,
                empirical_mean_mol=rescale_amount(amount,old,mean),
                empirical_mean_chain_equivalents=rescale_amount(amount,old,mean)*NA,
                volume_mean_plus_minus_SD_chain_equivalents=[rescale_amount(amount,old,v)*NA for v in [mean-sd,mean+sd]]))
    reactions=list(xml.iterfind('.//{*}reaction'))
    switches=[r for r in reactions if r.get('id').startswith(('vGac','vGin'))]
    need(len(reactions)==2998 and len(switches)==282)
    no_volume=all(not set(compartments)&{(e.text or '').strip() for e in r.iter() if e.tag.endswith('}ci')} for r in switches)
    need(no_volume)
    result=dict(schema='mcf10a_volume_amount_sensitivity_v1',input_sha256=PINS,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        empirical_volume_source=dict(doi='10.1186/s40170-024-00343-5',location='Supplementary Figure S1 caption',
            DOCX_sha256='ddcdd7c4ffbea26caa9618fbf37c5f2d00ee1a0d5b3c74c5163a5188af0a7f0b',
            total_cell_volume_pL=mean,SD_pL=sd,n=9,method='Scepter2.0, routine passage, serum-freeDMEM~1e5cells/mL'),
        assumed_cytoplasmic_fraction=fraction,measured_cytoplasmic_fraction=False,
        nominal_total_volume_pL=old,nominal_cytoplasm_volume_pL=old*fraction,
        empirical_cytoplasm_volume_pL=mean*fraction,empirical_cytoplasm_SD_pL=sd*fraction,
        amount_factor=mean/old,amount_factor_mean_plus_minus_SD=[(mean-sd)/old,(mean+sd)/old],
        Avogadro_SI=NA,legacy_source_Avogadro=6.023e23,
        count_convention='All chain/molecule equivalents use exactSI; legacy sourceAvogadro is shown separately for the one-copy RNA reference',
        legacy_RNA_copy_equivalents_at_nominal=concentrations['m_DUSP6']*1e-9*5.25e-12*6.023e23,
        initial=initial,integrated_translation_chains=chains,
        one_RNA_copy_nM_at_empirical_cytoplasm=1/(NA*mean*fraction*1e-12)*1e9,
        concentrations_held_fixed=True,new_solver_calls=0,new_parameters_adopted=0,
        scope='Conditional amount/observation transformation only; fractional counts are deterministic population means, not individual fractional molecules',
        not_full_model_invariance=dict(reactions=2998,gene_switches_without_named_volume_factor=282,
            native_compartments_L=compartments,reason='Gene switches and extracellular/mitochondrial compartments do not obey an established uniform volume homogeneity; native histories would need a separately defined resimulation'),
        uncertainty_scope='Mean±one published volumeSD sensitivity, not aCI, joint calibration, aqueous volume measurement or independent replicate estimate')
    body=(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (ROOT/'results/mcf10a_volume_sensitivity_v2.json').open('xb') as stream:need(stream.write(body)==len(body))


if __name__=='__main__':main()
