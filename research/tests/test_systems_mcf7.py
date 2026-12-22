import numpy as np
import pytest

from scripts import systems_mcf7 as m


def test_keep_only_unique_cross_platform_calls():
    row = [('1_at','A'),('2_s_at','A'),('3_x_at','B'),('4_at','C'),('4_at','C'),
           ('5_at','B'),('6_at','C /// F')]
    other = [('1_at','A'),('2_s_at','A'),('3_x_at','B'),('4_at','C'),('5_at','C'),('6_at','C /// F')]
    assert m.consensus(row,other,{'A','B','C'})=={'1_at':'A','2_s_at':'A'}


def test_registration_has_exact_gap_and_control():
    names = ['MCF7_dose_control_for_EGF','MCF7_dose_control_for_HRG']+[
        f'MCF7_dose_EGF_{d}nM_{t}min' for d in m.DOSES for t in m.MINUTES if (d,t)!=(10,60)]
    gsm = ['GSM'+str(148516+i) for i in range(len(names))]
    baseline,columns = m.schedule(names,gsm)
    assert baseline==0 and len(columns)==27 and (3,5) not in columns
    assert 1 not in columns.values()
    for bad in (names[1:],names[:-1],names+names[-1:]):
        with pytest.raises(ValueError):
            m.schedule(bad,gsm)
    with pytest.raises(ValueError):
        m.schedule(names,gsm[::-1])


def test_geometric_ratios_and_missing_sample():
    genes = ['A','B','C','D']
    mapping = {'1_at':'A','2_s_at':'A','3_at':'B','4_at':'B','5_at':'C'}
    def obs(key,control,treated):
        return [key,str(control),'blocked',str(treated),str(treated)]
    rows = [obs('1_at',1,2),obs('2_s_at',2,16),obs('3_at',1,8),obs('4_at',2,4),obs('5_at',0,1)]
    values = m.aggregate(genes,mapping,rows,0,{(0,0):2,(1,1):3})
    np.testing.assert_allclose(values['y'][:,0,0],[2.,2.,np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(values['strict'][:,1,1],[1.,np.nan,np.nan,np.nan],equal_nan=True)
    assert np.isnan(values['y'][:,3,5]).all()
    np.testing.assert_array_equal(values['count'],[2,2,0,0])
    with pytest.raises(ValueError):
        m.aggregate(genes,mapping,rows+rows[:1],0,{(0,0):2,(1,1):3})
