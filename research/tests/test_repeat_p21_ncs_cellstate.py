import numpy as np
from repeat_p21_ncs_cellstate import geminin_strata,split_growth


def test_original_geminin_threshold_uses_only_available_baseline():
    g=np.array([[4.,8.,5.,4.,5.],[2.,4.,4.,4.,4.]])
    at,now=geminin_strata(g,2);assert at.tolist()==[True,True] and now.tolist()==[True,True]


def test_growth_split_is_specific_to_each_field_and_uses_earlier_observations():
    z=np.zeros((4,19));z[:,10]=[1,2,100,200];assert split_growth(z,np.array(['a','a','b','b'])).tolist()==[False,True,False,True]
