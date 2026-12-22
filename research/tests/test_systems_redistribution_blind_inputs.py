import numpy as np
import pytest

from scripts import systems_redistribution_blind_inputs as controls


def example(r):
    common = np.arange(10000)
    chrom = np.arange(19301) % 21
    raw = np.arange(len(common)*4*r).reshape(len(common),2,2,r)
    return common, chrom, raw


@pytest.mark.parametrize('r', [2,3])
def test_one_control_only(r):
    axis, chrom, raw = example(r)
    for k in range(r):
        first = controls.packet(axis,chrom,raw,r,k)
        assert set(first)=={'common','chromosome','groups','pair'}
        np.testing.assert_array_equal(first['pair'],raw[:,0,:,k])
        np.testing.assert_array_equal(first['chromosome'],chrom[axis])
        assert set(first['groups'])==set(range(4))
        changed = raw.copy()
        changed[:,1] = -999
        changed[:,0,:,np.arange(r)!=k] = 123456
        second = controls.packet(axis,chrom,changed,r,k)
        for key in first:
            np.testing.assert_array_equal(first[key],second[key])
        assert not np.shares_memory(first['pair'],raw)


@pytest.mark.parametrize('error',['repeat','reverse','unmapped','chrom','count','column','index','few','negative'])
def test_bad_axes_and_counts(error):
    axis, chrom, raw = example(3)
    if error=='repeat':
        axis[1] = 0
    if error=='reverse':
        axis = axis[::-1]
    if error=='unmapped':
        axis[-1] = len(chrom)
    if error=='chrom':
        chrom %= 19
    if error=='count':
        raw = raw.astype(float)
        raw[-1,0,0,0] = .2
    if error=='negative':
        raw[-1,0,1,0] = -1
    if error=='column':
        raw = raw[...,:2]
    if error=='few':
        axis,raw = axis[:-1],raw[:-1]
    with pytest.raises(ValueError):
        controls.packet(axis,chrom,raw,3,3 if error=='index' else 0)


def test_refuse_mutated_manifest_and_program(tmp_path):
    import json
    here = tmp_path/'module.py'
    here.write_text('pass')
    for key in ('plan.md','program.json'):
        (tmp_path/key).write_text(json.dumps({'module.py':controls.sha(here)}))
    paths = ['plan.md','program.json']
    manifest = tmp_path/'frozen.sha256'
    manifest.write_text(''.join(f'{controls.sha(tmp_path/p)}  {p}\n' for p in paths))
    pin = controls.sha(manifest)
    controls.preflight(tmp_path,pin,tmp_path)
    here.write_text('changed')
    with pytest.raises(ValueError):
        controls.preflight(tmp_path,pin,tmp_path)
    here.write_text('pass')
    (tmp_path/'plan.md').write_text('changed')
    with pytest.raises(ValueError):
        controls.preflight(tmp_path,pin,tmp_path)
    with pytest.raises(ValueError):
        controls.preflight(tmp_path,'0'*64,tmp_path)
