"""Synthetic XML/array tests; no accepted journal, source rates or model calls."""
import copy
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from vhcell import erbb4_zero_demand as zero


def source():
    ratio='<apply><divide/><ci>FOXOnuc</ci><ci>k2781_3</ci></apply>'
    power='<apply><power/>'+ratio+'<ci>k2781_4</ci></apply>'
    hill='<apply><divide/>'+power+'<apply><plus/><cn>1</cn>'+power+'</apply></apply>'
    laws={
        'vTC61':'<apply><times/><apply><plus/><apply><times/><ci>k2781_1</ci><ci>ag_ERBB4</ci></apply><apply><times/><ci>k2781_2</ci><ci>ag_ERBB4</ci>'+hill+'</apply></apply><ci>Cytoplasm</ci></apply>',
        'vTCd61':'<apply><times/><ci>k2922</ci><ci>m_ERBB4</ci><ci>Cytoplasm</ci></apply>',
        'vTL61':'<apply><times/><ci>k63_1</ci><ci>m_ERBB4</ci><apply><divide/><ci>EIF4E</ci><apply><plus/><ci>k63_2</ci><ci>EIF4E</ci></apply></apply><ci>Cytoplasm</ci></apply>'}
    parameters={'k2781_1':'0','k2781_2':'0','k2781_3':'60','k2781_4':'4','k2922':'2.04e-05','k63_1':'0.01763978','k63_2':'100'}
    xml='<sbml><model timeUnits="second" volumeUnits="litre"><listOfCompartments><compartment id="Cytoplasm" size="5.25e-12" constant="true" units="litre"/></listOfCompartments><listOfSpecies>'
    xml+='<species id="m_ERBB4" compartment="Cytoplasm" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
    xml+=''.join('<species id="'+n+'" compartment="Cytoplasm" initialConcentration="1"/>' for n in ('ag_ERBB4','FOXOnuc','EIF4E','E4'))
    xml+='</listOfSpecies><listOfParameters>'+''.join('<parameter id="'+n+'" value="'+v+'" constant="true"/>' for n,v in parameters.items())+'</listOfParameters><listOfReactions>'
    for name,law in laws.items():
        xml+='<reaction id="'+name+'" reversible="false">'
        if name=='vTCd61':xml+='<listOfReactants><speciesReference species="m_ERBB4" stoichiometry="1" constant="true"/></listOfReactants>'
        else:xml+='<listOfProducts><speciesReference species="'+('m_ERBB4' if name=='vTC61' else 'E4')+'" stoichiometry="1" constant="true"/></listOfProducts>'
        xml+='<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">'+law+'</math></kineticLaw></reaction>'
    return (xml+'</listOfReactions></model></sbml>').encode()


def proof(xml=None):
    xml=source() if xml is None else xml
    with patch.object(zero,'SOURCE_SHA256',hashlib.sha256(xml).hexdigest()):
        return zero.prove_erbb4_zero(xml)


def arrays():
    events=[dict(name=n,reaction=r,product=p) for n,r,p in zip(zero.OLD_NAMES,zero.OLD_REACTIONS,zero.OLD_PRODUCTS)]
    events.extend(dict(name='G'+str(i),reaction='vOther'+str(i),product='P'+str(i)) for i in range(8,80))
    events[30]=dict(name='ERBB4_RNA',reaction='vTC61',product='m_ERBB4')
    events[31]=dict(name='ERBB4_protein',reaction='vTL61',product='E4')
    rates=np.full((6,10,80),2.,dtype='<f8');rates[:,:,10]=-0.
    rates[:,:,30]=np.array([1.,-1.]*5);rates[:,:,31]=np.array([-1e-60,9.]*5)
    flags=np.where(rates<0,4,0).astype(np.uint8);flags[:,:,31]|=8
    return rates,flags,events


class ZeroDemandTests(unittest.TestCase):
    def test_exact_rational_linear_proof(self):
        p=proof()
        self.assertTrue(p['passed']);self.assertEqual(p['RNA_initial'],'0')
        self.assertEqual(p['RNA_decay_per_second'],'51/2500000')
        self.assertEqual(p['RNA_nonzero_stoichiometric_writers'],{'vTC61':'1','vTCd61':'-1'})
        self.assertEqual(p['transcription_coefficients'],{'k2781_1':'0','k2781_2':'0'})
        self.assertTrue(p['unique_RNA_solution_identically_zero'])

    def test_semantic_source_mutations_rejected_even_with_fixture_hash_rebound(self):
        original=source()
        mutations=[
            original.replace(b'id="k2781_1" value="0"',b'id="k2781_1" value="0.1"'),
            original.replace(b'id="m_ERBB4" compartment="Cytoplasm" initialConcentration="0"',b'id="m_ERBB4" compartment="Cytoplasm" initialConcentration="1"'),
            original.replace(b'constant="true" units="litre"',b'constant="false" units="litre"'),
            original.replace(b'<model timeUnits=',b'<model conversionFactor="factor" timeUnits='),
            original.replace(b'</model>',b'<listOfRules><assignmentRule variable="m_ERBB4"/></listOfRules></model>'),
            original.replace(b'</model>',b'<listOfEvents><event id="hidden"/></listOfEvents></model>'),
            original.replace(b'</listOfReactions>',b'<reaction id="extra" reversible="false"><listOfProducts><speciesReference species="m_ERBB4" stoichiometry="1" constant="true"/></listOfProducts></reaction></listOfReactions>'),
            original.replace(b'id="k2922" value="2.04e-05"',b'id="k2922" value="0"'),
            original.replace(b'<ci>k63_1</ci><ci>m_ERBB4</ci>',b'<ci>k63_1</ci><ci>ag_ERBB4</ci>')]
        for xml in mutations:
            with self.subTest(xml=hashlib.sha256(xml).hexdigest()):
                with self.assertRaises(ValueError):proof(xml)

    def test_unknown_source_bytes_are_rejected(self):
        with self.assertRaises(ValueError):zero.prove_erbb4_zero(source())

    def test_replace_all_signs_uniformly_preserve_other_bits_and_input(self):
        rates,flags,events=arrays();before=rates.copy();p=proof()
        with patch.object(zero,'SOURCE_SHA256',p['source_sha256']):
            derived,report=zero.derive_demands(rates,flags,events,p)
        self.assertTrue(report['passed']);self.assertEqual(report['substituted_entries'],120)
        self.assertFalse(report['raw_snapshot_audit_passed'])
        self.assertTrue(report['old_eight_unchanged'])
        np.testing.assert_array_equal(derived[:,:,[30,31]].view(np.uint64),np.zeros((6,10,2),dtype='<f8').view(np.uint64))
        others=[i for i in range(80) if i not in (30,31)]
        np.testing.assert_array_equal(derived[:,:,others].view(np.uint64),rates[:,:,others].view(np.uint64))
        np.testing.assert_array_equal(rates.view(np.uint64),before.view(np.uint64))
        self.assertNotEqual(report['raw_sha256'],report['derived_sha256'])

    def test_nonERBB_negative_or_negative_input_rejected(self):
        for kind in ('rate','input','nonfinite','flag'):
            rates,flags,events=arrays();p=proof()
            if kind=='rate':rates[0,0,9]=-1e-99;flags[0,0,9]=4
            elif kind=='input':flags[0,0,9]=8
            elif kind=='nonfinite':rates[0,0,30]=np.nan;flags[0,0,30]=2
            else:flags[0,0,9]=16
            with self.subTest(kind=kind),patch.object(zero,'SOURCE_SHA256',p['source_sha256']):
                with self.assertRaises(ValueError):zero.derive_demands(rates,flags,events,p)

    def test_column_or_proof_tamper_rejected(self):
        rates,flags,events=arrays();p=proof()
        for bad_events,bad_proof in [(events[:30]+[dict(events[30],reaction='vTC62')]+events[31:],p),
                (events,dict(p,unique_RNA_solution_identically_zero=False)),(events[::-1],p)]:
            with self.subTest(),patch.object(zero,'SOURCE_SHA256',p['source_sha256']):
                with self.assertRaises(ValueError):zero.derive_demands(rates,flags,bad_events,bad_proof)


if __name__=='__main__':unittest.main()
