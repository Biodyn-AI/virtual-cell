import numpy as np

from repeat_p21_cambridge_nuclei import nuclear_labels, measure


def test_dna_segmentation_retains_physical_centers_and_excludes_border():
    y,x=np.indices((128,128))
    dna=np.full((128,128),80,dtype=np.uint16)
    centers=[(35,45),(35,56),(85,75),(0,100)]
    for cy,cx in centers:
        dna[(y-cy)**2+(x-cx)**2<6**2]=750
    labels=nuclear_labels(dna)
    assert labels.max()==3
    assert len({labels[y,x] for y,x in centers[:3]})==3
    assert labels[0,100]==0
    raw=measure(labels,dna,np.full_like(dna,320))
    np.testing.assert_equal(raw[:,0],[320]*3)
    assert np.all(raw[:,1]>40000)
    assert np.all(raw[:,2]>30)
