"""Synthetic source/reference fixtures; no accepted trajectory or source laws run."""
import copy
import hashlib
import json
import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from vhcell.expression_snapshot import (FLAG_BITS,assess,compile_births,eligible_owners,event_orders,replay)
from vhcell.expression_registry import canonical_law


def reference_fixture():
    columns=['gene','input_RNA_ENSEMBL','protein','rna_compartment','input_rna_compartment',
        'TC_extent_compartment','protein_compartment','TL_extent_compartment','EIF4E_dependency']
    genes=['PTEN','DUSP6','SPRY2','PIK3C2A','NEW','SHARED1','SHARED2','CASP9','BRAF','NUCLEAR']
    rows=[[g,'ENSG'+str(i),'stock'+str(i),0,0,0,0,0,1] for i,g in enumerate(genes)]
    rows[5][2]=rows[6][2]='shared';rows[-1][3]=1
    registry=dict(columns=columns,rows=rows,compartments=[{'id':'Cytoplasm'},{'id':'Nucleus'}],
        literal_annotation_disagreements=[[8,'CASP9','stock7','PCSK9']],preexisting_identity_review={})
    entries=[];summaries=[];rna=[];protein=[]
    for i,g in enumerate(genes):
        entries.append(dict(gene=g,summary_candidates=[i],status='MANE_reference_candidates_SPARCED_isoform_unresolved'))
        summaries.append(dict(summary_record_index=i,symbol=g,Ensembl_Gene='ENSG'+str(i)+'.1',
            RefSeq_nuc='NM_'+str(i)+'.1',RefSeq_prot='NP_'+str(i)+'.1',MANE_status='MANE Select'))
        for collection,prefix,kind,counts in [(rna,'NM_','rna',dict(A=2,C=1,G=1,T=2)),
                (protein,'NP_','protein',dict(M=1,A=1))]:
            collection.append(dict(accession=prefix+str(i)+'.1',provider='RefSeq',kind=kind,
                composition=dict(character_counts=counts,length=sum(counts.values()),sha256_normalized='a'*64)))
    entries[8]['summary_candidates'].append(100)
    return registry,dict(gene_entries=entries,selected_summary_rows=summaries,
        selected_fasta_records={'rna':rna,'protein':protein})


def source_fixture(expression=None):
    expression=expression or '<apply><times/><ci>k2788_1</ci><ci>m_A</ci><ci>Nucleus</ci></apply>'
    xml='''<sbml><model timeUnits="second"><listOfCompartments>
    <compartment id="Cytoplasm" size="3"/><compartment id="Nucleus" size="2"/>
    </listOfCompartments><listOfSpecies><species id="m_A"/><species id="A"/></listOfSpecies>
    <listOfParameters><parameter id="k2788_1" value="4"/><parameter id="k2788_2" value="9"/></listOfParameters>
    <listOfReactions><reaction id="vTC1" reversible="false"><listOfProducts><speciesReference species="m_A" stoichiometry="1"/></listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">'''+expression+'''</math></kineticLaw></reaction>
    <reaction id="vTL1" reversible="false"><listOfProducts><speciesReference species="A" stoichiometry="1"/></listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>m_A</ci><ci>Cytoplasm</ci></apply></math></kineticLaw></reaction>
    </listOfReactions></model></sbml>'''
    events=[dict(name='A_RNA',reaction='vTC1',product='m_A',extent_compartment='Nucleus'),
        dict(name='A_protein',reaction='vTL1',product='A',extent_compartment='Cytoplasm')]
    root=ET.fromstring(xml);laws=[n for n in root.iter() if n.tag.endswith('}math')]
    digest={}
    for family,law in zip(('vTC','vTL'),laws):
        body=canonical_law(law);digest[family]=hashlib.sha256((family+'1\0'+str(len(body))+'\0').encode()+body).hexdigest()
    return xml,dict(law_family_sha256=digest),events


def arithmetic(node,resolve):
    kind=node.tag.rsplit('}',1)[-1]
    if kind=='math':return arithmetic(node[0],resolve)
    if kind=='ci':return resolve(node.text)
    if kind=='cn':return float(node.text)
    values=[arithmetic(x,resolve) for x in list(node)[1:]]
    if node[0].tag.endswith('}times'):return math.prod(values)
    if node[0].tag.endswith('}divide'):return values[0]/values[1]
    raise ValueError('fixture grammar')


class SnapshotTests(unittest.TestCase):
    def test_same_row_single_pair_and_explicit_exclusions(self):
        r,m=reference_fixture();owners=eligible_owners(r,m)
        self.assertEqual([x['gene'] for x in owners],['PTEN','DUSP6','SPRY2','PIK3C2A','NEW'])
        self.assertEqual(owners[-1]['RNA']['accession'],'NM_4.1')
        self.assertEqual(owners[-1]['protein_reference']['accession'],'NP_4.1')
        all_events,selected=event_orders(r,owners)
        self.assertEqual([x['reaction'] for x in selected],['vTC1','vTL1','vTC2','vTL2','vTC3','vTL3','vTC4','vTL4','vTC5','vTL5'])
        self.assertEqual(len(all_events),20)

    def test_ambiguous_sequence_or_cross_gene_reference_rejected(self):
        for change in ('sequence','gene'):
            with self.subTest(change=change):
                r,m=reference_fixture()
                if change=='sequence':m['selected_fasta_records']['rna'][4]['composition']['character_counts']={'N':6}
                elif change=='gene':m['selected_summary_rows'][4]['Ensembl_Gene']='OTHER.1'
                with self.assertRaises(ValueError):eligible_owners(r,m)

    def test_missing_TL_remains_missing(self):
        r,m=reference_fixture();r['rows'][4][2]=None;r['rows'][4][6:8]=[None,None]
        owners=eligible_owners(r,m);events,_=event_orders(r,owners)
        self.assertNotIn('vTL5',[x['reaction'] for x in events]);self.assertIn('vTC5',[x['reaction'] for x in events])

    def test_literal_extent_volume_and_TCoff_not_destination_rescale(self):
        xml,r,e=source_fixture();compiled=compile_births(xml,r,e)
        v=np.array([[[2.,0.]],[[2.,0.]]]);rates,flags,errors=replay(compiled,['m_A','A'],v,
            [dict(transcription_off=False),dict(transcription_off=True)],arithmetic)
        np.testing.assert_allclose(rates[:,0],[[16e-9,6e-9],[0.,6e-9]],rtol=1e-15,atol=0)
        self.assertFalse(flags.any());self.assertEqual(errors,[])

    def test_signed_values_preserved_selected_gate_is_separate(self):
        xml,r,e=source_fixture();compiled=compile_births(xml,r,e)
        rates,flags,_=replay(compiled,['m_A','A'],np.array([[[-2.,0.]]]),[dict(transcription_off=False)],arithmetic)
        self.assertLess(rates[0,0,0],0);self.assertTrue(flags[0,0,0]&FLAG_BITS['negative_state_input'])
        self.assertFalse(assess(rates,flags,[0])['passed'])
        self.assertTrue(assess(rates,flags,[])['passed'])

    def test_domain_error_records_nan_and_continues_other_laws(self):
        xml,r,e=source_fixture('<apply><divide/><ci>Nucleus</ci><ci>A</ci></apply>')
        rates,flags,errors=replay(compile_births(xml,r,e),['m_A','A'],np.array([[[2.,0.]]]),
            [dict(transcription_off=False)],arithmetic)
        self.assertTrue(np.isnan(rates[0,0,0]));self.assertAlmostEqual(rates[0,0,1],6e-9,places=22)
        self.assertEqual(flags[0,0,0]&3,3);self.assertEqual(errors,[[0,0,0,'ZeroDivisionError']])
        self.assertFalse(assess(rates,flags,[1])['passed'])

    def test_source_mutation_or_wrong_extent_rejected(self):
        xml,r,e=source_fixture()
        for altered in (xml.replace('value="4"','value="nan"'),xml.replace('stoichiometry="1"','stoichiometry="2"'),
                xml.replace('<times/>','<exp/>'),xml.replace('<ci>Nucleus</ci>','<ci>Cytoplasm</ci>')):
            with self.subTest():
                with self.assertRaises(ValueError):compile_births(altered,r,e)

    def test_unflagged_negative_and_wrong_TCoff_type_rejected(self):
        with self.assertRaises(ValueError):assess(np.array([[[-1.]]]),np.zeros((1,1,1),np.uint8),[0])
        xml,r,e=source_fixture()
        with self.assertRaises(ValueError):replay(compile_births(xml,r,e),['m_A','A'],np.zeros((1,1,2)),
            [dict(transcription_off='false')],arithmetic)

    def test_changing_parameter_or_compartment_is_not_a_constant(self):
        xml,r,e=source_fixture()
        for altered in (xml.replace('id="k2788_1" value="4"','id="k2788_1" value="4" constant="false"'),
                xml.replace('id="Nucleus" size="2"','id="Nucleus" size="2" constant="false"')):
            with self.subTest():
                with self.assertRaises(ValueError):compile_births(altered,r,e)

    def test_two_negative_factors_positive_selected_rate_still_fails_domain(self):
        xml,r,e=source_fixture('<apply><times/><ci>m_A</ci><ci>A</ci><ci>Nucleus</ci></apply>')
        rates,flags,_=replay(compile_births(xml,r,e),['m_A','A'],np.array([[[-2.,-3.]]]),
            [dict(transcription_off=False)],arithmetic)
        self.assertGreater(rates[0,0,0],0)
        checked=assess(rates,flags,[0])
        self.assertTrue(checked['selected_nonnegative_gate'])
        self.assertFalse(checked['selected_input_domain_gate'])
        self.assertFalse(checked['passed'])
        self.assertTrue(assess(rates,flags,[])['passed'])


if __name__=='__main__':unittest.main()
