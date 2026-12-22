"""Source extraction tests use toy syntax and scalar arithmetic, never AMPK."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.ampk_reference import extract_reference, activity_pair, validate_profile_order, FLUXES, REVERSIBLE

TOY=b'''class Example(eqx.Module):
    k: float
    def __call__(self,t,y,args):
        kOnAMP=args[0]
        kOffAMP=args[1]
        AMP_AMPK=args[2]
        AMP=y[0]
        AMPK=y[1]
        J1=kOnAMP*AMP*AMPK-kOffAMP*AMP_AMPK
        d_AMP=-J1
        d_AMPK=J1
        return [d_AMP,d_AMPK]
'''


def scalar(node,variables):
    return eval(compile(ast.fix_missing_locations(ast.Expression(node)),'toy-activity','eval'),{},variables)


class SourceExtraction(unittest.TestCase):
    def test_all29_registered_activity_pairs_are_explicit_and_positive_on_toy_domain(self):
        self.assertEqual(len(FLUXES),29);self.assertEqual(len(set(FLUXES)),29)
        for name in FLUXES:
            formula=REVERSIBLE[name][0] if name in REVERSIBLE else name
            original=ast.parse(formula,mode='eval').body
            p,n=activity_pair(name,original)
            names={node.id for node in ast.walk(original) if isinstance(node,ast.Name)}|{name}
            values={key:2. for key in names}
            with self.subTest(flux=name):
                positive,negative=scalar(p,values),scalar(n,values)
                self.assertGreaterEqual(positive,0);self.assertGreaterEqual(negative,0)
                self.assertAlmostEqual(positive-negative,scalar(original,values))

    def test_J1_exact_source_terms_and_activity(self):
        positive,negative=activity_pair('J1',ast.parse('kOnAMP*AMP*AMPK-kOffAMP*AMP_AMPK',mode='eval').body)
        v={'kOnAMP':2.,'AMP':3.,'AMPK':4.,'kOffAMP':5.,'AMP_AMPK':1.}
        self.assertEqual(scalar(positive,v),24.);self.assertEqual(scalar(negative,v),5.)

    def test_JAK_and_JCK_direction_is_the_source_signed_numerator(self):
        cases=[('JAK','(num_for-num_rev)/den_ak',{'num_for':7.,'num_rev':2.,'den_ak':5.},1.4,.4),
               ('JCK','(num_revCK-num_forCK)/den_ck',{'num_revCK':3.,'num_forCK':9.,'den_ck':2.},1.5,4.5)]
        for name,expression,values,expected_positive,expected_negative in cases:
            with self.subTest(name=name):
                p,n=activity_pair(name,ast.parse(expression,mode='eval').body)
                self.assertEqual(scalar(p,values),expected_positive)
                self.assertEqual(scalar(n,values),expected_negative)
                self.assertAlmostEqual(scalar(p,values)-scalar(n,values),scalar(ast.parse(expression,mode='eval').body,values))

    def test_unexpected_reversible_formula_rejected(self):
        with self.assertRaises(ValueError):activity_pair('JCK',ast.parse('(num_forCK-num_revCK)/den_ck',mode='eval').body)

    def test_flux_function_preserves_prefix_class_and_nonmutation(self):
        before=ast.dump(ast.parse(TOY),include_attributes=False)
        info=extract_reference(TOY,hashlib.sha256(TOY).hexdigest(),'Example')
        self.assertEqual(before,ast.dump(ast.parse(TOY),include_attributes=False))
        self.assertEqual(info['state_order'],['AMP','AMPK']);self.assertEqual(info['parameter_order'],['kOnAMP','kOffAMP','AMP_AMPK'])
        function=info['flux_node'];namespace={}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),'toy-flux','exec'),namespace)
        state=[2.,3.];parameters=(4.,1.,5.);model=SimpleNamespace(k=9.)
        signed,positive,negative=namespace['source_flux_observations'](model,0,state,parameters)
        self.assertEqual((signed,positive,negative),([19.],[24.],[5.]))
        self.assertEqual(state,[2.,3.]);self.assertEqual(model.__dict__,{'k':9.})
        self.assertTrue(info['prefix_equal']);self.assertTrue(info['class_ast_unchanged'])

    def test_wrong_hash_and_mutating_rhs_rejected(self):
        with self.assertRaises(ValueError):extract_reference(TOY,'0'*64,'Example')
        bad=TOY.replace(b'        J1=',b'        self.k=0\n        J1=')
        with self.assertRaises(ValueError):extract_reference(bad,hashlib.sha256(bad).hexdigest(),'Example')

    def test_profile_order_is_exact_not_a_key_set(self):
        info=extract_reference(TOY,hashlib.sha256(TOY).hexdigest(),'Example')
        validate_profile_order(info,{'init_conds':{'AMP':2.,'AMPK':3.},
            'params':['kOnAMP','kOffAMP','AMP_AMPK'],'nominal_params':{'kOnAMP':4.,'kOffAMP':1.,'AMP_AMPK':5.}},
            {'metab_params_basal':{'k':9.},'metab_params_stress':{'k':.09}})
        with self.assertRaises(ValueError):validate_profile_order(info,
            {'init_conds':{'AMPK':3.,'AMP':2.},'params':['kOnAMP','kOffAMP','AMP_AMPK'],
             'nominal_params':{'kOnAMP':4.,'kOffAMP':1.,'AMP_AMPK':5.}},
            {'metab_params_basal':{'k':9.},'metab_params_stress':{'k':.09}})


if __name__=='__main__':unittest.main()
