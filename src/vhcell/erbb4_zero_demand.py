"""Exact ERBB4 zero-birth scenario, separate from the failed signed snapshot."""
from fractions import Fraction
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np

SOURCE_SHA256='b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
OLD_NAMES=('PTEN_RNA','PTEN_protein','DUSP6_RNA','DUSP6_protein','SPRY2_RNA','SPRY2_protein','PIK3C2A_RNA','PIK3C2A_protein')
OLD_REACTIONS=('vTC102','vTL102','vTC92','vTL92','vTC68','vTL68','vTC81','vTL81')
OLD_PRODUCTS=('m_PTEN','PTEN','m_DUSP6','MKP3','m_SPRY2','Sp','m_PIK3C2A','PI3K2')
CONDITIONS=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight','EGF_1nM_SPRY2_TCoff','EGF_1nM_SPRY2_TCoff_tight')
ERBB4_EVENTS=(('ERBB4_RNA','vTC61','m_ERBB4'),('ERBB4_protein','vTL61','E4'))


def _tag(node):return node.tag.rsplit('}',1)[-1]
def _child(node,name):return next((x for x in node if _tag(x)==name),None)
def _indexed(nodes):
    rows={n.get('id'):n for n in nodes}
    if None in rows or len(rows)!=len(nodes):raise ValueError('Unique explicit source identifiers required')
    return rows


def _ast(node):
    """Literal arithmetic structure with rational constants; no law evaluation."""
    kind=_tag(node)
    if kind=='math' and len(node)==1:return _ast(node[0])
    if kind=='ci' and not len(node):return ('ci',(node.text or '').strip())
    if kind=='cn' and not len(node):return ('cn',str(Fraction((node.text or '').strip())))
    if kind=='apply' and len(node)>1:return (_tag(node[0]),*(_ast(x) for x in list(node)[1:]))
    raise ValueError('Unexpected ERBB4 proof arithmetic structure')


def _json(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def _proof_hash(proof):return hashlib.sha256(_json({k:v for k,v in proof.items() if k!='proof_sha256'})).hexdigest()
def _array_hash(array):return hashlib.sha256(np.asarray(array).astype('<f8',copy=False).tobytes(order='C')).hexdigest()


def prove_erbb4_zero(xml):
    """Prove the scalar zero invariant for the exact immutable source.

    This is conditional on a regular classical source trajectory and unchanged
    ERBB4 initializers/coefficients. It does not prove full-network existence,
    uniqueness, positivity, or absence of an existing ERBB4 protein stock.
    """
    payload=xml.encode('utf-8') if isinstance(xml,str) else bytes(xml)
    if hashlib.sha256(payload).hexdigest()!=SOURCE_SHA256:raise ValueError('Exact source bytes required before parsing')
    try:root=ET.fromstring(payload)
    except ET.ParseError as error:raise ValueError('Readable pinned XML required') from error
    model=_child(root,'model')
    if (model is None or model.get('timeUnits')!='second' or model.get('volumeUnits')!='litre'
            or model.get('conversionFactor') is not None
            or any(len(_child(model,n) or []) for n in ('listOfRules','listOfEvents','listOfInitialAssignments','listOfFunctionDefinitions'))):
        raise ValueError('No hidden writes, functions or model conversion factor permitted')
    species=_indexed(_child(model,'listOfSpecies'));parameters=_indexed(_child(model,'listOfParameters'))
    compartments=_indexed(_child(model,'listOfCompartments'));reactions=_indexed(_child(model,'listOfReactions'))
    if any(s.get('conversionFactor') is not None for s in species.values()):
        raise ValueError('No species conversion factor permitted')
    rna=species['m_ERBB4'];volume=compartments['Cytoplasm']
    if (rna.get('compartment')!='Cytoplasm' or rna.get('constant')!='false'
            or rna.get('boundaryCondition')!='false' or rna.get('hasOnlySubstanceUnits')!='false'
            or rna.get('initialAmount') is not None or Fraction(rna.get('initialConcentration'))!=0
            or volume.get('constant')!='true' or volume.get('units')!='litre'
            or Fraction(volume.get('size'))!=Fraction('5.25e-12')):
        raise ValueError('Exact zero concentration and positive fixed cytoplasmic volume required')
    values={'k2781_1':'0','k2781_2':'0','k2781_3':'60','k2781_4':'4',
        'k2922':'2.04e-05','k63_1':'0.01763978','k63_2':'100'}
    for name,value in values.items():
        p=parameters[name]
        if p.get('constant')!='true' or Fraction(p.get('value'))!=Fraction(value):
            raise ValueError('Exact fixed ERBB4 proof coefficient required: '+name)
    writers={}
    for name,reaction in reactions.items():
        delta=Fraction(0)
        for field,sign in [('listOfReactants',-1),('listOfProducts',1)]:
            for ref in _child(reaction,field) or []:
                if ref.get('species')!='m_ERBB4':continue
                if ref.get('constant')!='true' or len(ref):raise ValueError('Fixed ordinary RNA stoichiometry required')
                delta+=sign*Fraction(ref.get('stoichiometry','1'))
        if delta: writers[name]=str(delta)
    if writers!={'vTC61':'1','vTCd61':'-1'}:raise ValueError('Only the literal RNA birth and linear decay may write RNA')
    ci=lambda name:('ci',name)
    power=('power',('divide',ci('FOXOnuc'),ci('k2781_3')),ci('k2781_4'))
    expected={
        'vTC61':('times',('plus',('times',ci('k2781_1'),ci('ag_ERBB4')),
            ('times',ci('k2781_2'),ci('ag_ERBB4'),('divide',power,('plus',('cn','1'),power)))),ci('Cytoplasm')),
        'vTCd61':('times',ci('k2922'),ci('m_ERBB4'),ci('Cytoplasm')),
        'vTL61':('times',ci('k63_1'),ci('m_ERBB4'),('divide',ci('EIF4E'),('plus',ci('k63_2'),ci('EIF4E'))),ci('Cytoplasm'))}
    for name,expression in expected.items():
        reaction=reactions[name];law=_child(reaction,'kineticLaw')
        if (reaction.get('reversible')!='false' or law is None
                or any(len(_child(law,n) or []) for n in ('listOfLocalParameters','listOfParameters'))
                or _ast(_child(law,'math'))!=expression):raise ValueError('Literal ERBB4 kinetic law changed: '+name)
    # Verify explicit gross birth/decay directions, not just a canceling net row.
    for name,field,product in [('vTC61','listOfProducts','m_ERBB4'),('vTCd61','listOfReactants','m_ERBB4'),('vTL61','listOfProducts','E4')]:
        reaction=reactions[name];refs=_child(reaction,field)
        other='listOfReactants' if field=='listOfProducts' else 'listOfProducts'
        if (refs is None or len(refs)!=1 or refs[0].get('species')!=product
                or refs[0].get('constant')!='true' or len(refs[0])
                or Fraction(refs[0].get('stoichiometry','1'))!=1 or len(_child(reaction,other) or [])):
            raise ValueError('Unambiguous one-way source extent required: '+name)
    proof={'schema':'erbb4_zero_birth_proof_v1','passed':True,'source_sha256':SOURCE_SHA256,
        'RNA_initial':'0','RNA_species':'m_ERBB4','protein_birth_product':'E4',
        'RNA_nonzero_stoichiometric_writers':writers,
        'transcription_coefficients':{'k2781_1':'0','k2781_2':'0'},
        'Hill_denominator':'1+(FOXOnuc/60)^4 >= 1 for every finite real FOXOnuc',
        'cytoplasmic_volume_litre':str(Fraction('5.25e-12')),'RNA_decay_per_second':str(Fraction('2.04e-05')),
        'scalar_equation':'m_prime=-(51/2500000)*m; m(0)=0',
        'unique_RNA_solution_identically_zero':True,'transcription_identically_zero':True,
        'translation_zero_on_ordinary_domain':True,'translation_domain':'100+EIF4E != 0; EIF4E>=0 is sufficient',
        'regular_trajectory_only':True,'full_network_uniqueness_or_positivity_proved':False,
        'existing_protein_stock_assigned_zero':False,
        'applicability':'Unchanged source initializers and proof coefficients; accepted controls alter only E initial and SPRY2 k2788_1/k2788_2.'}
    proof['proof_sha256']=_proof_hash(proof)
    return proof


def derive_demands(raw,selected_flags,events,proof):
    """Return a fresh source-invariant scenario; never repair or relabel raw.

    Both columns are assigned +0 at all sixty paired case/time points, including
    every positive, negative and zero residue. No epsilon or sign selection is
    involved. Flags must be the authenticated snapshot's actual-input flags.
    """
    if (proof.get('schema')!='erbb4_zero_birth_proof_v1' or proof.get('passed') is not True
            or proof.get('source_sha256')!=SOURCE_SHA256 or proof.get('proof_sha256')!=_proof_hash(proof)
            or proof.get('unique_RNA_solution_identically_zero') is not True
            or proof.get('transcription_identically_zero') is not True
            or proof.get('translation_zero_on_ordinary_domain') is not True):
        raise ValueError('Authenticated exact source zero proof required')
    rates=np.asarray(raw);flags=np.asarray(selected_flags)
    if (rates.shape!=(6,10,80) or rates.dtype!=np.dtype('<f8') or not np.isfinite(rates).all()
            or flags.shape!=rates.shape or flags.dtype!=np.dtype('uint8')
            or np.any(flags&0xf0) or np.any(flags&3)
            or not np.array_equal((flags&4)!=0,rates<0)):
        raise ValueError('Finite source float64/uint8 grid and exact flag binding required')
    records=[(e['name'],e['reaction'],e['product']) for e in events]
    if (len(records)!=80 or len({e[0] for e in records})!=80 or len({e[1] for e in records})!=80
            or records[:8]!=list(zip(OLD_NAMES,OLD_REACTIONS,OLD_PRODUCTS))
            or any(records.count(e)!=1 for e in ERBB4_EVENTS)):
        raise ValueError('Exact two ERBB4 columns and unchanged accepted first-eight order required')
    columns=[records.index(e) for e in ERBB4_EVENTS];others=[i for i in range(80) if i not in columns]
    if np.any(rates[:,:,others]<0) or np.any(flags[:,:,others]&8):
        raise ValueError('Every other78 rate and actual species input must be nonnegative')
    derived=rates.copy(order='C');derived[:,:,columns]=0.
    old_raw={name:_array_hash(a[:,:8]) for name,a in zip(CONDITIONS,rates)}
    old_derived={name:_array_hash(a[:,:8]) for name,a in zip(CONDITIONS,derived)}
    unchanged=bool(np.array_equal(rates[:,:,others].view(np.uint64),derived[:,:,others].view(np.uint64)))
    if not unchanged or old_raw!=old_derived:raise ValueError('Unchanged owner bits/projection required')
    before=rates[:,:,columns];after=derived[:,:,columns]
    report={'schema':'erbb4_zero_demand_scenario_v1','passed':True,'source_sha256':SOURCE_SHA256,
        'proof_sha256':proof['proof_sha256'],'raw_snapshot_audit_passed':False,
        'raw_snapshot_failure_reclassified':False,'source_concentrations_modified':False,
        'substituted_columns':columns,'substituted_reactions':['vTC61','vTL61'],
        'substituted_entries':120,'positive_entries_before':int(np.count_nonzero(before>0)),
        'negative_entries_before':int(np.count_nonzero(before<0)),
        'numerically_nonzero_entries_before':int(np.count_nonzero(before)),
        'bitwise_changed_entries':int(np.count_nonzero(before.view(np.uint64)!=after.view(np.uint64))),
        'before_minimum_by_event':before.min(axis=(0,1)).tolist(),
        'before_maximum_by_event':before.max(axis=(0,1)).tolist(),
        'raw_sha256':_array_hash(rates),'derived_sha256':_array_hash(derived),
        'flags_sha256':hashlib.sha256(flags.tobytes(order='C')).hexdigest(),
        'old_eight_unchanged':old_raw==old_derived,'old_eight_raw_sha256_by_case':old_raw,
        'old_eight_derived_sha256_by_case':old_derived,'nonERBB78_bitwise_unchanged':unchanged,
        'nonERBB78_rate_and_input_domain_passed':True,
        'ordinary_EIF4E_domain':'EIF4E>=0 inherited from unchanged old-eight translation input flags; no denominator repair.',
        'scope':'Fresh source-exact zero-birth demand scenario, not clipping, native state correction, isoform assignment, processing cost or full-network positivity proof.'}
    return derived,report
