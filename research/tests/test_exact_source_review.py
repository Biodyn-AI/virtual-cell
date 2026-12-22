"""Independent saved-point replay math, without importing production helpers."""

from fractions import Fraction as F
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('exact_source_review',Path(__file__).resolve().parents[1]/'scripts/review_four_owner_exact.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


class ExactSourceReviewTests(unittest.TestCase):
    def test_sparse_native_primal_is_parsed_without_rounding_or_silent_aliases(self):
        text='status = OPTIMAL\nstatus OPTIMAL\n Value = 0\nVARS:\nx0 = 1/1000000000000000000000000000\nREDUCED COST:\nPI:\nSLACK:\n'
        self.assertEqual(review.read_primal(text,2,1),(F(1,10**27),F(0)))
        for before,after in [('x0 =','x2 ='),('x0 =','x00 ='),('1/1000000000000000000000000000','nan'),
                             ('Value = 0','Value = 1'),('status = OPTIMAL','status = INFEASIBLE')]:
            with self.subTest(after=after),self.assertRaises(ValueError):
                review.read_primal(text.replace(before,after),2,1)

    def toy(self):
        # feed0, maintenance1, task/delivery2..9, excluded column10.
        rows=[[(0,F(1)),(1,F(-1))]+[(2+2*i,F(-(i+1))) for i in range(4)]]
        rows += [[(2+2*i,F(1)),(3+2*i,F(-1))] for i in range(4)]
        bounds=[(F(0),F(100)),(F(1),F(1))]+[(F(0),F(10))]*8+[(F(0),F(10))]
        baseline=(F(1),F(1))+(F(0),)*9;axes=[]
        for i in range(4):
            point=list(baseline);point[0]+=4*(i+1);point[2+2*i]=point[3+2*i]=F(4);axes.append(tuple(point))
        return rows,bounds,tuple(range(10)),baseline,axes,[(2+2*i,3+2*i) for i in range(4)]

    def test_full_sparse_rows_bounds_and_outside_zeros_are_independent(self):
        rows,bounds,allowed,base,axes,pairs=self.toy()
        review.check_sparse(rows,bounds,axes[0],allowed)
        for index in [0,1,10]:
            point=list(axes[0]);point[index]+=F(1,10**27)
            with self.subTest(index=index),self.assertRaises(ValueError):review.check_sparse(rows,bounds,point,allowed)
        with self.assertRaises(ValueError):review.check_sparse(rows+[[(0,F(1))]],bounds,axes[0],allowed)

    def test_common_nonzero_background_and_all_sixteen_corners_pass(self):
        rows,bounds,allowed,base,axes,pairs=self.toy()
        record=review.check_family(rows,bounds,allowed,base,axes,pairs,[F(1)]*4)
        self.assertEqual(record['corner_count'],16)
        self.assertEqual(record['full_points_checked'],21)
        self.assertEqual(record['full_row_checks'],21*len(rows))
        self.assertFalse(record['baseline_all_fluxes_zero'])

    def test_tiny_balanced_cross_owner_birth_and_wrong_axis_are_rejected(self):
        rows,bounds,allowed,base,axes,pairs=self.toy()
        for change in ['cross_owner','scale','baseline']:
            bad=[list(point) for point in axes];b=list(base)
            if change=='cross_owner':bad[0][4]=bad[0][5]=F(1,10**27);bad[0][0]+=F(2,10**27)
            elif change=='scale':bad[0][2]=bad[0][3]=F(2);bad[0][0]=F(3)
            else:b[2]=b[3]=F(1,10**27);b[0]+=F(1,10**27)
            with self.subTest(change=change),self.assertRaises(ValueError):
                review.check_family(rows,bounds,allowed,b,bad,pairs,[F(1)]*4)


if __name__=='__main__':unittest.main()
