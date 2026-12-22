"""Artificial assays and explicit authorization checks for the two locked tables."""
import pytest
import numpy as np
from scripts import systems_redistribution_forecast as forecast


def test_names_and_nominees_stay_fixed():
    assert forecast.PAIR=='50%:regional_core+regional_mixed'
    assert len(set(forecast.METHODS))==len(forecast.METHODS)==185
    assert forecast.METHODS[173]==forecast.NOMINEE=='profile_consensus'
    assert list(forecast.PANELS)==['Colorado_primary','Karolinska_primary',
                                  'Colorado_sensitivity','Karolinska_sensitivity']


@pytest.mark.parametrize('bad',['order','negative','missing','shape','bounds','width'])
def test_reject_unsafe_assay(bad):
    axis = np.arange(12000)
    raw = np.ones((12000,2,2,3))
    forecast.check(axis,raw)
    if bad=='order':
        axis[0] = axis[1]
    elif bad=='negative':
        raw[3000,0,1,1] = -1.
    elif bad=='missing':
        raw[99,1,0,2] = np.nan
    elif bad=='shape':
        raw = raw[:,:,:,:2]
    elif bad=='bounds':
        axis[-1] = 19301
    else:
        raw = raw[:-1]
    with pytest.raises(ValueError):
        forecast.check(axis,raw)


def test_overlay_allows_only_verified_split(tmp_path):
    import shutil
    split = forecast.split_file()
    directory = tmp_path/'overlay/scripts'
    directory.mkdir(parents=True)
    path = directory/split.name
    shutil.copyfile(split,path)
    forecast.check_overlay(tmp_path)
    (directory/'extra.py').write_text('# Unexpected file')
    with pytest.raises(ValueError):
        forecast.check_overlay(tmp_path)


def test_outer_packet_includes_only_fixed_method_order(tmp_path):
    axis = np.arange(24)
    chrom = np.array([str(1+i%22) for i in axis])
    groups = forecast.issue.split.split_axis(chrom)
    older = np.ones((173,len(axis),3))
    combined = np.ones((185,len(axis),3))
    names = forecast.METHODS
    def save(name,labels,v):
        with (tmp_path/name).open('wb') as f:
            np.savez(f,common=axis,chromosome=chrom,groups=groups,labels=labels,predictions=v)
    save('older.npz',names[:173],older)
    save('new.npz',names,combined)
    forecast.verify_bank(tmp_path/'new.npz',tmp_path/'older.npz',axis)
    combined[0,2,1] *= 2
    save('new.npz',names,combined)
    with pytest.raises((AssertionError,ValueError)):
        forecast.verify_bank(tmp_path/'new.npz',tmp_path/'older.npz',axis)
