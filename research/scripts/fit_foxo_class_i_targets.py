"""Fit two exploratory nuclear-FOXO RNA responses from independently deposited parental-cell assays."""
import argparse
import csv
from hashlib import sha256
from math import isfinite, log2
from pathlib import Path
import xml.etree.ElementTree as ET

import libsbml
from fit_erk_rna_response import background
from fit_pip3_a66_transfer import workbook_cells
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from vhcell.erk_rna_response import transcription_map
from vhcell.rna_regulation_profiles import build_research_profile

TARGETS={'CTNNB1':'NM_001904','MDM2':'NM_006879'}
PLAN=ROOT/'docs/FOXO3_CLASS_I_TARGET_TRANSFER_PLAN.md'
OUTPUT=RESULTS/'smit_foxo_rna_coefficients.json.gz'
PINS={'s005':'189fb05d8a9de47fddad432b775a930dc626ae24c585ff6b2a97073a778cd5a0',
      's006':'f77ededfdeb135afa755c444141c3bda0be46e3441e6b6a5427c4ca8b4f1cb1a'}


def normalized_occupancy(amount, reference, half):
    require(isfinite(amount) and reference>0 and half>0,'Invalid FOXO occupancy')
    positive=max(amount,1e-9)
    return (positive/(half+positive))/(reference/(half+reference))


def fit_exponent(foxo_changes,target_changes,reference,half):
    require(len(foxo_changes)==len(target_changes)>0,'Different donor conditions')
    coordinates=[log2(normalized_occupancy(reference*2**x,reference,half)) for x in foxo_changes]
    denominator=sum(x*x for x in coordinates)
    require(denominator>0,'No donor change in nuclear FOXO availability')
    return max(0.,sum(x*y for x,y in zip(coordinates,target_changes))/denominator)


def donor_tables(folder):
    registry=set(read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'])
    enrolled={};counts={}
    for suffix,sheet in [('s005','UpOl2'),('s006','DownOL2')]:
        path=folder/f'oncotarget-07-2596-{suffix}.xlsx'
        require(sha(path)==PINS[suffix],'Different FOXO3 expression deposit')
        cells=workbook_cells(path,sheet);symbols={k:v for k,v in cells.items() if k.startswith('A') and k[1:].isdigit()}
        counts[sheet]=len([v for v in symbols.values() if v!='symbol'])
        for addr,symbol in symbols.items():
            gene='FOXO3' if symbol=='FOXO3A' else symbol
            if gene not in registry:
                continue
            row=addr[1:]; require(gene not in enrolled,'Ambiguous donor target')
            enrolled[gene]=dict(log2=[cells['B'+row],cells['E'+row]],p=[cells['D'+row],cells['G'+row]],
                                refseq=cells['J'+row],sheet=sheet,row=int(row))
    require(set(enrolled)==set(TARGETS)|{'FOXO3'} and enrolled['FOXO3']['refseq']=='NM_001455'
            and all(enrolled[g]['refseq']==ref for g,ref in TARGETS.items()),'Changed donor overlap or transcript identity')
    return enrolled,counts


def apply_foxo_targets(xml,fit):
    require(sha256(xml.encode()).hexdigest()==fit['parent_sbml_sha256'],'The FOXO donor needs the registered parent')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    ref=fit['reference_nM'];half=fit['half_nM']
    require(model.getSpecies('FOXOnuc').getInitialConcentration()==ref and model.getSpecies('FOXOnuc').getCompartment()=='Nucleus',
            'Different nuclear FOXO reference pool')
    reactions=transcription_map(ET.fromstring(xml),TARGETS)
    # The guard prevents negative trial states in the stiff solver from entering the fractional power.
    f='piecewise(FOXOnuc, FOXOnuc > 1e-9, 1e-9)'
    relative=f'(({f})/({half}+({f})))/({ref}/({half}+{ref}))'
    for gene in sorted(TARGETS):
        reaction=model.getReaction(reactions[gene][0])
        require(reaction.getNumProducts()==1 and reaction.getProduct(0).getSpecies()=='m_'+gene,'Wrong RNA birth')
        law=reaction.getKineticLaw();native=libsbml.formulaToL3String(law.getMath())
        require('FOXOnuc' not in native,'Parent already carries this regulation')
        key='foxo_occupancy_gain_'+gene
        parameter=model.createParameter();parameter.setId(key);parameter.setConstant(True)
        parameter.setValue(fit['gains'][gene]);parameter.setUnits('dimensionless')
        math=libsbml.parseL3Formula(f'({native})*pow(({relative}),{key})')
        require(math is not None and law.setMath(math)==libsbml.LIBSBML_OPERATION_SUCCESS,'Invalid FOXO rate law')
    return libsbml.writeSBMLToString(doc)


def fit(folder):
    enrolled,counts=donor_tables(folder)
    source=ROOT/'data/sparced/input_files/GeneReg.txt'
    with source.open() as stream:
        rows=list(csv.reader(stream,delimiter='\t'))
    col=rows[0].index('FOXOnuc');egfr,=[r for r in rows if r[0]=='EGFR']
    hill,half=map(float,egfr[col].split(';'))
    require(hill==4. and half==60.,'Native half-response reference changed')
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(parent);ref=doc.getModel().getSpecies('FOXOnuc').getInitialConcentration()
    foxo=enrolled['FOXO3']['log2'];gains={g:fit_exponent(foxo,enrolled[g]['log2'],ref,half) for g in TARGETS}
    report=dict(reference_nM=ref,half_nM=half,gains=gains,donor_rows=enrolled,reported_genes=counts,
                donor_model_log2={g:[v*log2(normalized_occupancy(ref*2**x,ref,half)) for x in foxo] for g,v in gains.items()},
                parent_sbml_sha256=sha256(parent.encode()).hexdigest(),workbook_sha256=PINS,
                source_sha256={p.name:sha(p) for p in (PLAN,source,Path(__file__))})
    report['sbml_sha256']=sha256(apply_foxo_targets(parent,report).encode()).hexdigest()
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('folder',type=Path)
    args=cli.parse_args();save(OUTPUT,fit(args.folder))
