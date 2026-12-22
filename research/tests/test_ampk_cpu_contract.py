"""Pure preparation tests: no staged dependency or source function is imported."""
import ast
import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from vhcell.ampk_cpu_contract import (
    helper_definition, synthetic_exact, require_contract, runtime_paths,
    ReadOnlyReuseFinder, SolverCallObserver,
)

ARGS='rhs,rhs_stress,y0,Ca_stress,Ca_index,params,times,rtol=1e-6,atol=1e-6,tmax_init=1000.,pcoeff=0,icoeff=1,dcoeff=0,solver=dfrx.Kvaerno5(),dt0=1e-10,n_chekpoints=1000'
SOURCE=('raise RuntimeError("must never execute module")\n'
        'def solve_traj_timeDepCaMKK('+ARGS+'):\n    return jnp.asarray(y0)\n').encode()


class Preparation(unittest.TestCase):
    def test_missing_complete_dependency_set_rejected_before_file_access(self):
        import run_ampk_cpu_contract as runner
        from unittest.mock import patch
        with patch.object(runner,'ROOT',Path('/nonexistent-contract-fixture')):
            with self.assertRaisesRegex(ValueError,'complete dependency'):
                runner.authenticate({'input_sha256':{}})

    def test_solver_observation_passes_identical_arguments_and_result(self):
        from types import SimpleNamespace
        state=[1.,.2];solution=SimpleNamespace(ys=[SimpleNamespace(shape=(1,)),SimpleNamespace(shape=(1,))])
        calls=[]
        def delegated(*args,**kwargs):calls.append((args,kwargs));return solution
        module=SimpleNamespace(diffeqsolve=delegated,other=object())
        observer=SolverCallObserver(module)
        returned=observer.diffeqsolve(None,None,0,.2,1e-10,state,args=(.7,.3,.9))
        self.assertIs(returned,solution);self.assertIs(calls[0][0][5],state)
        self.assertIs(observer.states[0],state);self.assertIs(observer.outputs[0],solution.ys)
        self.assertIs(observer.other,module.other)
        self.assertEqual(observer.records[0]['input_shapes'],[[],[]])
        self.assertEqual(observer.records[0]['output_shapes'],[[1],[1]])

    def test_select_exact_unchanged_function_without_module_evaluation(self):
        node,metadata=helper_definition(SOURCE,hashlib.sha256(SOURCE).hexdigest())
        self.assertIsInstance(node,ast.FunctionDef)
        self.assertEqual(metadata['argument_order'][:7],['rhs','rhs_stress','y0','Ca_stress','Ca_index','params','times'])
        self.assertEqual(metadata['free_names'],['dfrx','jnp'])
        self.assertEqual(metadata['defaults']['n_chekpoints'],'1000')

    def test_changed_duplicate_unsafe_global_and_wrong_signature_rejected(self):
        sources=[SOURCE+b'changed',SOURCE+SOURCE,
                 SOURCE.replace(b'jnp.asarray(y0)',b'__import__("os")'),
                 SOURCE.replace(b'Ca_index,',b'wrong_index,')]
        for i,body in enumerate(sources):
            expected=hashlib.sha256(SOURCE if i==0 else body).hexdigest()
            with self.subTest(i=i),self.assertRaises(ValueError):helper_definition(body,expected)

    def test_exact_contract_schema_and_closed_scope_required(self):
        plan={'schema':'ampk_synthetic_cpu_contract_v1','status':'FROZEN_ROOT_REVIEWED',
              'action':'synthetic_cpu_api_only','human_model_calls':False}
        require_contract(plan,'a','a')
        for key,value in [('schema','stage_v1'),('status','DRAFT'),
                          ('action','human_model'),('human_model_calls',True)]:
            with self.subTest(key=key),self.assertRaises(ValueError):require_contract({**plan,key:value},'a','a')
        with self.assertRaises(ValueError):require_contract(plan,'changed','a')

    def test_analytic_solution_matches_initial_and_ode_derivative(self):
        initial=[1.,.2];rates=[.7,.3,.9]
        self.assertEqual(synthetic_exact(initial,rates,0),initial)
        h=1e-7;later=synthetic_exact(initial,rates,h)
        self.assertAlmostEqual((later[0]-initial[0])/h,-.7,places=6)
        self.assertAlmostEqual((later[1]-initial[1])/h,.12,places=6)
        with self.assertRaises(ValueError):synthetic_exact(initial,[.7,.3,.7],1)

    def test_import_paths_do_not_expose_entire_shared_site(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);stdlib=base/'stdlib';stdlib.mkdir()
            (stdlib/'lib-dynload').mkdir();stage=base/'staged';stage.mkdir()
            paths=runtime_paths([stage],stdlib)
            self.assertEqual(paths,[str(stage),str(stdlib),str(stdlib/'lib-dynload')])
            self.assertNotIn('site-packages',' '.join(paths))

    def test_read_only_reuse_finder_only_exposes_registered_top_level(self):
        with tempfile.TemporaryDirectory() as directory:
            site=Path(directory);(site/'allowed.py').write_text('raise RuntimeError("not executed")\n')
            (site/'foreign.py').write_text('raise RuntimeError("not executed")\n')
            finder=ReadOnlyReuseFinder({'allowed':{'site_root':str(site),'dist_info':str(site/'allowed-1.dist-info')}})
            self.assertEqual(Path(finder.find_spec('allowed',None).origin),site/'allowed.py')
            self.assertIsNone(finder.find_spec('foreign',None))
            self.assertIsNone(finder.find_spec('allowed.child',[str(site)]))


if __name__=='__main__':unittest.main()
