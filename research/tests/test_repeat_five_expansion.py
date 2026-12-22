from io import BytesIO
import unittest
import numpy as np
from scripts.repeat_five_expansion import selected_counts, mapping, duplicated, summarize

def fixture(x):
    file=BytesIO()
    np.savez_compressed(file,x=x)
    file.seek(0)
    return np.load(file,allow_pickle=False)

class Expansion(unittest.TestCase):
    def test_allowed_bytes_only(self):
        x=np.arange(4*256*6,dtype=np.int64).reshape(4,256,6)
        x[[0,2]]=-1
        x[:,:,3]=-1
        expected=np.delete(x[[1,3]],3,axis=2)
        with fixture(x) as z:
            p=selected_counts(z,'x',4,np.array([1,3]))
            np.testing.assert_array_equal(p,expected)
            for bad in ([2],[1,1],[3,1],[-1],[4],[]):
                with self.assertRaises(ValueError):
                    selected_counts(z,'x',4,np.array(bad))
            with self.assertRaises(ValueError):
                selected_counts(z,'bad',4,np.array([1,3]))

    def test_bad_shape(self):
        for x in (np.ones((4,256,7),int),np.ones((4,256,6)),np.asfortranarray(np.ones((4,256,6),int))):
            with fixture(x) as z,self.assertRaises(ValueError):
                selected_counts(z,'x',4,np.array([0,2]))

    def test_map(self):
        names=np.array(['Oxford-11','MGB-22','HCC-33'])
        owners=np.array([0,1,2,0,0,1,2,2])
        first=np.array([0,2])
        idx=np.array([0,2,3,4,6,7])
        sites=np.array(['Oxford','HCC','Oxford','Oxford','HCC','HCC'])
        m=mapping(names,owners,first,sites,idx,np.repeat(1/6,6))
        self.assertEqual(m['owners'].tolist(),[0,1,0,0,1,1])
        self.assertEqual(m['block_number'].tolist(),[0,0,1,2,1,2])
        self.assertEqual(m['original_block'].tolist(),idx.tolist())
        self.assertEqual(m['original_owner'].tolist(),[0,2])
        self.assertEqual(m['name'][3],m['names'][0])
        self.assertNotEqual(m['names'][0],names[0])
        np.testing.assert_allclose(m['mass'],[.5,.5])
        x=np.ones((6,256,5),int)
        x[2,1]=0
        row=summarize(m,x,'Oxford')
        self.assertEqual(row['visible_zeros'],1)
        self.assertEqual(row['at_least_2'],1)
        self.assertEqual(row['at_least_4'],0)

    def test_duplicates(self):
        xy=np.arange(4*256*11,dtype=int).reshape(4,256,11)+1
        owners=np.array([0,1,2,0])
        sites=np.array(['a','a','b','a'])
        xy[0,0]=xy[3,1]
        xy[0,1]=xy[1,2]
        xy[0,2]=xy[2,3]=0
        d=duplicated(xy[:,:,:5],xy[:,:,5:],owners,sites)
        self.assertEqual([d[k] for k in ('within_owner_profiles','across_owner_profiles','across_source_profiles')],[1,2,1])
        self.assertEqual(d['extra_identical_rows'],3)
        self.assertEqual(d['rows_in_duplicated_profiles'],6)
        self.assertEqual(d['high_across_source_profiles'],0)
        self.assertEqual(d['high_across_owner_profiles'],1)
        self.assertEqual(d['duplicate_block_bags'],0)
        xy[1]=xy[2,::-1]
        d=duplicated(xy[:,:,:5],xy[:,:,5:],owners,sites)
        self.assertEqual(d['duplicate_block_bags'],1)
        self.assertEqual(d['duplicate_ordered_blocks'],0)
