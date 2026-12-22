"""Sparse projection and four-axis feasible-region guards; no solver calls."""

from fractions import Fraction as F
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from vhcell.exact_support import (
    from_csr, support_union, restrict_operator, lift_flux, verify_flux,
    si_ceilings, axis_bounds, certify_axes, rectangle_witness, sparse_lp,
)


class ExactSupportTests(unittest.TestCase):
    def test_constraint_identity_uses_variable_name_not_bound_display(self):
        path=Path(__file__).resolve().parents[1]/'scripts/prepare_four_owner_exact_lp.py'
        spec=importlib.util.spec_from_file_location('source_constraint_preflight',path)
        preflight=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight)
        class Variable:
            type='continuous'
            def __init__(self,name):self.name=name
            def __str__(self):return '0 <= '+self.name+' <= 1000.0'
        forward,reverse=Variable('r'),Variable('r_reverse')
        expression=SimpleNamespace(as_coefficients_dict=lambda:{forward:1.,reverse:-1.})
        model=SimpleNamespace(variables=[forward,reverse],
            reactions=[SimpleNamespace(forward_variable=forward,reverse_variable=reverse)],
            constraints={'m':SimpleNamespace(lb=0,ub=0,expression=expression)})
        operator=from_csr(csr_matrix([[1.]]),[(0,1000)],['m'],['r'])
        self.assertEqual(preflight.verify_only_source_linear_constraints(model,operator)['additional_constraints'],0)

    def toy(self):
        # supply0; task/port pairs1..8; unused9; obligatory background10.
        matrix = np.zeros((6,11))
        matrix[0,0] = 1
        matrix[0,10] = -1
        for i in range(4):
            matrix[0,1+2*i] = -(i+1)
            matrix[1+i,1+2*i] = 1
            matrix[1+i,2+2*i] = -1
        matrix[5,9] = 1
        bounds = [(0,100)]+[(0,10)]*8+[(0,10),(1,2)]
        operator = from_csr(csr_matrix(matrix),bounds,
            ['m'+str(i) for i in range(6)],['r'+str(i) for i in range(11)])
        pairs = ((1,2),(3,4),(5,6),(7,8))
        ceilings = (F(1,10),F(1,20),F(1,30),F(1,40))
        baseline = [F(0)]*11; baseline[0] = baseline[10] = F(1)
        axes=[]
        for i,(task,port) in enumerate(pairs):
            point=baseline.copy();point[task]=point[port]=4*ceilings[i]
            point[0]=1+(i+1)*point[task];axes.append(tuple(point))
        return operator,pairs,ceilings,tuple(baseline),tuple(axes)

    def test_forced_nonzero_column_is_included_without_observed_support(self):
        operator,_,_,_,axes=self.toy()
        saved=np.array(axes,dtype=np.float64);saved[:,10]=0
        allowed=support_union(operator,saved)
        self.assertIn(10,allowed)
        self.assertNotIn(9,allowed)
        self.assertEqual(allowed,tuple(range(9))+(10,))

    def test_any_nonzero_including_1e_minus_27_is_retained(self):
        operator,_,_,_,axes=self.toy()
        saved=np.array(axes,dtype=np.float64);saved[0,9]=1e-27
        self.assertIn(9,support_union(operator,saved))

    def test_projection_drops_only_exact_zero_rows_and_lifts_literal_zeros(self):
        operator,_,_,baseline,axes=self.toy()
        allowed=support_union(operator,np.array(axes,dtype=np.float64))
        projection=restrict_operator(operator,allowed)
        self.assertEqual(projection['kept_rows'],tuple(range(5)))
        self.assertEqual(projection['dropped_rows'],(5,))
        lifted=lift_flux(tuple(axes[0][i] for i in allowed),allowed,11)
        self.assertEqual(lifted,axes[0]);self.assertEqual(lifted[9],F(0))
        verify_flux(operator,lifted,allowed=allowed)
        for indices in [(0,0),(1,0),(99,)]:
            with self.subTest(indices=indices),self.assertRaises(ValueError):
                lift_flux([F(0)]*len(indices),indices,11)

    def test_nonzero_rhs_cannot_be_dropped_and_forced_bounds_cannot_be_removed(self):
        operator,_,_,_,axes=self.toy()
        allowed=support_union(operator,np.array(axes,dtype=np.float64))
        with self.assertRaises(ValueError): restrict_operator(operator,allowed[:-1])
        matrix=csr_matrix([[1.,0.],[0.,1.]])
        another=from_csr(matrix,[(0,1),(0,1)],['a','b'],['x','y'],rhs=[0,1])
        with self.assertRaises(ValueError): restrict_operator(another,(0,))

    def test_full_source_row_and_outside_zero_checks_are_exact(self):
        operator,_,_,baseline,axes=self.toy()
        allowed=support_union(operator,np.array(axes,dtype=np.float64))
        for index in [0,2,9,10]:
            point=list(axes[0]);point[index]+=F(1,10**27)
            if index==10: point[index]=F(0)  # forced native bound
            with self.subTest(index=index),self.assertRaises(ValueError):
                verify_flux(operator,point,allowed=allowed)

    def test_common_zero_event_baseline_need_not_be_all_flux_zero(self):
        operator,pairs,ceilings,baseline,axes=self.toy()
        allowed=support_union(operator,np.array(axes,dtype=np.float64))
        certificate=certify_axes(operator,baseline,axes,pairs,ceilings,allowed)
        self.assertTrue(certificate['full_source_exact_feasibility'])
        self.assertFalse(certificate['baseline_all_fluxes_zero'])
        witness=rectangle_witness(baseline,axes,ceilings,ceilings)
        verify_flux(operator,witness,allowed=allowed)
        self.assertEqual(witness[10],1)
        for (task,port),ceiling in zip(pairs,ceilings):
            self.assertEqual(witness[task],ceiling);self.assertEqual(witness[port],ceiling)
        for requested in [(F(0),)*4,tuple(x/2 for x in ceilings)]:
            other=rectangle_witness(baseline,axes,ceilings,requested)
            verify_flux(operator,other,allowed=allowed)
            self.assertEqual(other[10],1)

    def test_axis_guard_rejects_cross_owner_birth_wrong_scale_and_delivery(self):
        operator,pairs,ceilings,baseline,axes=self.toy()
        allowed=support_union(operator,np.array(axes,dtype=np.float64))
        for changed in ['cross_owner','scale','delivery','baseline']:
            bad=[list(x) for x in axes];base=list(baseline)
            if changed=='cross_owner':bad[0][3]=bad[0][4]=F(1,10**27);bad[0][0]+=2*F(1,10**27)
            elif changed=='scale':bad[0][0]=1+(bad[0][0]-1)/2;bad[0][1]/=2;bad[0][2]/=2
            elif changed=='delivery':bad[0][2]+=F(1,10**27)
            else:base[1]=base[2]=F(1,10**27);base[0]+=F(1,10**27)
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                certify_axes(operator,base,bad,pairs,ceilings,allowed)

    def test_rectangle_queries_outside_declared_independent_box_are_rejected(self):
        _,_,ceilings,baseline,axes=self.toy()
        for requested in [(-F(1,10),0,0,0),(2*ceilings[0],0,0,0),(0,0,0)]:
            with self.subTest(requested=requested),self.assertRaises(ValueError):
                rectangle_witness(baseline,axes,ceilings,requested)

    def test_binary64_and_new_SI_conversion_are_exact(self):
        operator=from_csr(csr_matrix([[.1]]),[(0,1)],['m'],['r'])
        self.assertEqual(operator.rows[0][0][1],F(*(.1).as_integer_ratio()))
        self.assertNotEqual(operator.rows[0][0][1],F(1,10))
        raw=(1e-27,2e-27,3e-27,4e-27)
        converted=si_ceilings(raw)
        self.assertEqual(converted[0],F(*(1e-27).as_integer_ratio())*36000000000000000)
        pair=((0,1),(2,3),(4,5),(6,7))
        source=from_csr(csr_matrix((1,8),dtype=np.float64),[(0,1)]*8,['m'],list('abcdefgh'))
        fixed=axis_bounds(source,pair,converted,0)
        self.assertEqual(fixed[0],(4*converted[0],4*converted[0]))
        self.assertTrue(all(bound==(0,0) for bound in fixed[2:]))

    def test_sparse_export_uses_nonzero_terms_and_wraps_without_dense_rows(self):
        operator,_,_,_,axes=self.toy()
        projection=restrict_operator(operator,support_union(operator,np.array(axes,dtype=np.float64)))
        text=sparse_lp(projection['operator'],line_width=50)
        self.assertIn('r0:',text);self.assertNotIn('r5:',text)
        self.assertIn('+ 0 x9',text)  # declaration for forced background
        self.assertTrue(all(len(line)<=50 for line in text.splitlines()))
        self.assertNotIn('0 x9 =',text)  # no fabricated coefficient row


if __name__=='__main__':unittest.main()
