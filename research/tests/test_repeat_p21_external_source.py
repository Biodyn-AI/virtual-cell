import numpy as np
from repeat_p21_external_source import harvard_cells, candidate_roster


def test_marker_intensity_is_read_only_for_the_requested_cells():
    class Monitor(dict):
        def __getitem__(self, k):
            if k == 'O' and self.get('AB') == 'p21 Waf1/Cip1' and self['R'] == 'unrequested':
                raise AssertionError('A held measurement was accessed')
            return super().__getitem__(k)
    rows=[]
    for cell in ('eligible','unrequested'):
        for marker,cycle,val in [('p-Rb S807/S811','Cycle-2','3'),('Hoechst33342','Cycle-1','4'),('Hoechst33342','Cycle-2','5'),('p21 Waf1/Cip1','Cycle-1','42')]:
            rows.append(Monitor(P='A01',Q='3',R=cell,U='7',C='0',I=cycle,AB=marker,O=val))
    measured, outcomes=harvard_cells(rows,{'A01/3/eligible'})
    np.testing.assert_equal(measured['A01/3/unrequested']['features'],[3,28,7])
    assert measured['A01/3/eligible']['dna2'] == 35
    assert outcomes == {'A01/3/eligible':42}


def test_per_field_sampling_is_order_independent_and_masks_previous_calibrators():
    rows={str(i):dict(field='f'+str(i%2),features=[i,i,i]) for i in range(24)}
    first=candidate_roster('harvard',rows,set(),4)[0]
    assert list(first)==list(candidate_roster('harvard',dict(reversed(list(rows.items()))),set(),4)[0])
    assert len(first)==8
    selected,*_=candidate_roster('zurich',rows,set(first),100)
    assert len(selected)==16 and set(first).isdisjoint(selected)
