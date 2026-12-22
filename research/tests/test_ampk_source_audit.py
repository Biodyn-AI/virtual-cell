"""Read-only AST inventory checks; never import or call model source."""
import ast
import hashlib

import pytest
from vhcell.ampk_source_audit import linear_flux_coefficients, derivative_inventory, weighted_balance


def test_exact_linear_flux_arithmetic_and_cancellation():
    expression=ast.parse('-Jgly+2*JAK+Jhydro-Joxphos+JCK-J2-J5',mode='eval').body
    names={'Jgly','JAK','Jhydro','Joxphos','JCK','J2','J5'}
    assert linear_flux_coefficients(expression,names)=={'Jgly':-1,'JAK':2,'Jhydro':1,'Joxphos':-1,'JCK':1,'J2':-1,'J5':-1}
    assert linear_flux_coefficients(ast.parse('J1-J1',mode='eval').body,{'J1'})=={}


@pytest.mark.parametrize('text',['J1*J2','J1/2','J1**2','f(J1)','unknown','1','0.5*J1'])
def test_nonlinear_unknown_and_noninteger_flux_expressions_rejected(text):
    with pytest.raises(ValueError):linear_flux_coefficients(ast.parse(text,mode='eval').body,{'J1','J2'})


def source():
    return b'''raise RuntimeError("must never execute")
class Model:
    def __call__(self,t,y,args):
        ATP=y[0]
        Bound=y[1]
        Jbind=args[0]*ATP
        d_ATP=-Jbind
        d_Bound=Jbind
        return [d_ATP,d_Bound]
'''


def test_borrowed_nucleotide_requires_bound_state_in_moiety():
    raw=source();inventory=derivative_inventory(raw,hashlib.sha256(raw).hexdigest(),'Model')
    assert inventory['state_order']==['ATP','Bound']
    assert weighted_balance(inventory['derivatives'],{'ATP':1})=={'Jbind':-1}
    assert weighted_balance(inventory['derivatives'],{'ATP':1,'Bound':1})=={}
    assert inventory['source_function_calls']==0


def test_hash_and_return_state_order_fail_closed():
    raw=source()
    with pytest.raises(ValueError):derivative_inventory(raw,'0'*64,'Model')
    raw=raw.replace(b'return [d_ATP,d_Bound]',b'return [d_Bound,d_ATP]')
    with pytest.raises(ValueError):derivative_inventory(raw,hashlib.sha256(raw).hexdigest(),'Model')
