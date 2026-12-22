"""Tiny source fixtures only; no engine, sequence, rate or target access."""
import copy
import unittest
import xml.etree.ElementTree as ET
from vhcell.expression_registry import build_registry

S='http://www.sbml.org/sbml/level3/version2/core'
M='http://www.w3.org/1998/Math/MathML'


def fixture():
    root=ET.Element(f'{{{S}}}sbml');model=ET.SubElement(root,f'{{{S}}}model',timeUnits='second',substanceUnits='nmol')
    compartments=ET.SubElement(model,f'{{{S}}}listOfCompartments')
    for name in ['Cytoplasm','Nucleus','Extracellular','Mitochondrion']:
        ET.SubElement(compartments,f'{{{S}}}compartment',id=name,size='1',units='litre',constant='true')
    species=ET.SubElement(model,f'{{{S}}}listOfSpecies')
    for name,comp in [('m_A','Cytoplasm'),('m_B','Nucleus'),('m_C','Cytoplasm'),('P','Cytoplasm')]:
        item=ET.SubElement(species,f'{{{S}}}species',id=name,compartment=comp,boundaryCondition='false',constant='false')
        if name=='P':ET.SubElement(item,f'{{{S}}}annotation').text='A B'
    reactions=ET.SubElement(model,f'{{{S}}}listOfReactions')
    for index,gene in enumerate('ABC',1):
        for family in ['vTC','vTL']:
            if family=='vTL' and index==3:continue
            reaction=ET.SubElement(reactions,f'{{{S}}}reaction',id=family+str(index),reversible='false')
            products=ET.SubElement(reaction,f'{{{S}}}listOfProducts')
            ET.SubElement(products,f'{{{S}}}speciesReference',species='m_'+gene if family=='vTC' else 'P',stoichiometry='1')
            law=ET.SubElement(reaction,f'{{{S}}}kineticLaw');math=ET.SubElement(law,f'{{{M}}}math')
            apply=ET.SubElement(math,f'{{{M}}}apply');ET.SubElement(apply,f'{{{M}}}times')
            ET.SubElement(apply,f'{{{M}}}cn').text='1'
            ET.SubElement(apply,f'{{{M}}}ci').text='ag_'+gene if family=='vTC' else 'm_'+gene
            if family=='vTL' and index==1:ET.SubElement(apply,f'{{{M}}}ci').text='EIF4E'
            ET.SubElement(apply,f'{{{M}}}ci').text='Nucleus' if index==2 else 'Cytoplasm'
    omics='gene\tcomp\nA\tCytoplasm\nB\tNucleus\nC\tCytoplasm\n'
    table='species\tcompartment\tAnnotation_ENSEMBL\tAnnotation_HGNC\n'
    table+='m_A\tCytoplasm\tENSG1\tA\nm_B\tCytoplasm\tENSG2\tB\nm_C\tCytoplasm\tENSG2\tC\n'
    return root,omics,table


def audit(root=None):
    original,omics,table=fixture();return build_registry(ET.tostring(original if root is None else root),omics,table)


class RegistryTests(unittest.TestCase):
    def test_missing_slots_shared_products_and_literal_volumes(self):
        registry=audit();self.assertEqual(registry['counts']['transcription'],3)
        self.assertEqual(registry['counts']['translation'],2)
        self.assertEqual(registry['missing_translation_indices'],[3])
        self.assertEqual(registry['shared_stock_writers'],{'P':[1,2]})
        columns=registry['columns'];a,b,c=[dict(zip(columns,row))for row in registry['rows']]
        legend=registry['compartments']
        self.assertEqual(legend[b['rna_compartment']]['id'],'Nucleus')
        self.assertEqual(legend[b['input_rna_compartment']]['id'],'Cytoplasm')
        self.assertEqual(legend[b['TL_extent_compartment']]['id'],'Nucleus')
        self.assertEqual(legend[b['protein_compartment']]['id'],'Cytoplasm')
        self.assertEqual([a['EIF4E_dependency'],b['EIF4E_dependency'],c['EIF4E_dependency']],[1,0,None])
        self.assertIsNone(c['protein'])
        self.assertEqual(registry['input_gene_id_collisions'],{'ENSG2':['B','C']})

    def test_degradation_prefix_does_not_create_birth_or_change_law_digest(self):
        root,_,_=fixture();reactions=root.find(f'.//{{{S}}}listOfReactions')
        ET.SubElement(reactions,f'{{{S}}}reaction',id='vTLCd99',reversible='false')
        ET.SubElement(reactions,f'{{{S}}}reaction',id='vTCd99',reversible='false')
        self.assertEqual(audit(root)['law_family_sha256'],audit()['law_family_sha256'])

    def test_bad_birth_shape_and_wrong_rna_fail(self):
        original,_,_=fixture()
        for failure in ['stoich','reactant','reversible','wrong_rna','wrong_TC_product','duplicate']:
            root=copy.deepcopy(original);reaction=root.find(f'.//{{{S}}}reaction')
            if failure=='stoich':reaction.find(f'{{{S}}}listOfProducts')[0].set('stoichiometry','2')
            elif failure=='reactant':ET.SubElement(ET.SubElement(reaction,f'{{{S}}}listOfReactants'),f'{{{S}}}speciesReference',species='P')
            elif failure=='reversible':reaction.set('reversible','true')
            elif failure=='wrong_TC_product':reaction.find(f'{{{S}}}listOfProducts')[0].set('species','m_B')
            elif failure=='duplicate':root.find(f'.//{{{S}}}listOfReactions').append(copy.deepcopy(reaction))
            else:
                tl=[x for x in root.iter(f'{{{S}}}reaction')if x.get('id')=='vTL2'][0]
                [x for x in tl.iter(f'{{{M}}}ci')if x.text=='m_B'][0].text='m_A'
            with self.subTest(failure=failure),self.assertRaises(ValueError):audit(root)

    def test_law_canonical_digest_preserves_semantics_without_evaluation(self):
        root,_,_=fixture();baseline=audit(root)['law_family_sha256']
        for ci in root.iter(f'{{{M}}}ci'):ci.text='  '+ci.text+'  '
        self.assertEqual(audit(root)['law_family_sha256'],baseline)
        next(root.iter(f'{{{M}}}cn')).text='2'
        self.assertNotEqual(audit(root)['law_family_sha256']['vTC'],baseline['vTC'])
        self.assertEqual(audit(root)['law_family_sha256']['vTL'],baseline['vTL'])

    def test_annotations_are_flagged_without_renaming(self):
        root,_,_=fixture();next(root.iter(f'{{{S}}}annotation')).text='UNRELATED'
        registry=audit(root)
        self.assertEqual(registry['literal_annotation_disagreements'],[[1,'A','P','UNRELATED'],[2,'B','P','UNRELATED']])
        self.assertEqual([row[0]for row in registry['rows']],['A','B','C'])
        self.assertEqual([row[2]for row in registry['rows']],['P','P',None])
        root,omics,table=fixture();table=table.replace('ENSG2\tB','ENSG2\tOTHER')
        registry=build_registry(ET.tostring(root),omics,table)
        self.assertEqual(registry['input_RNA_HGNC_disagreements'],[[2,'B','OTHER']])


if __name__=='__main__':unittest.main()
