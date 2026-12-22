import numpy as np

from repeat_p21_cambridge_score import block_mean, marker_endpoints


def test_mean_gives_each_cell_line_plate_well_and_field_equal_weight():
    keys=[('MCF7','a','A','1'),('MCF7','a','A','2'),('MCF7','a','B','1'),
          ('MCF7','b','A','1'),('HMEC','d','A','1')]
    bank=np.array([[0.],[2.],[3.],[6.],[8.]])
    assert block_mean(keys,bank)[0]==6


def test_optical_readouts_reuse_one_preissued_mask_and_exclude_other_nuclei_from_background():
    labels=np.zeros((30,30),int);labels[6:17,5:16]=1;labels[6:17,18:28]=2
    signal=np.full(labels.shape,9,np.uint16);signal[labels==1]=30;signal[labels==2]=300
    actual=marker_endpoints(labels,signal,np.array([1]))
    np.testing.assert_equal(actual,[[30,30,21]])


def test_endpoint_transfer_only_accesses_preissued_fields_after_signed_manifest(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import tifffile
    import pytest
    from repeat_p21_cambridge_score import outcomes
    from repeat_turnover_external_data import digest

    field='MCF7/plate/A01/1'
    np.savez(tmp_path/'cambridge_frozen.npz',ids=[field+'/1'],fields=[field])
    manifest=tmp_path/'issue_manifest.json'
    manifest.write_text(json.dumps({'frozen':digest(tmp_path/'cambridge_frozen.npz')}))
    rows=[dict(line='MCF7',well='A01',field=i,channels={'3':{'file':f'field{i}.tif'}}) for i in [1,2]]
    (tmp_path/'field_geometry.json').write_text(json.dumps({'plates':{'plate':{'fields':rows}}}))
    (tmp_path/'masks').mkdir()
    labels=np.zeros((30,30),np.uint16);labels[6:17,5:16]=1
    mask=tmp_path/'masks/plate_A01_1.npz'
    np.savez(mask,labels=labels)
    (tmp_path/'cambridge_packet.json').write_text(json.dumps({'masks':{mask.stem:digest(mask)}}))
    accessed=[]
    def retrieve(path, relative):
        accessed.append(relative)
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        optical=np.full(labels.shape,9,np.uint16);optical[labels==1]=30
        tifffile.imwrite(path,optical)
    monkeypatch.setattr('repeat_p21_cambridge_score.fetch',retrieve)
    with pytest.raises(FileNotFoundError):outcomes(tmp_path)
    assert not accessed
    (tmp_path/'issue_restore.json').write_text(json.dumps({'issue_manifest':digest(manifest)}))
    outcomes(tmp_path)
    assert accessed==['p21/plate/field1.tif']
    with np.load(tmp_path/'cambridge_outcomes.npz') as b:
        np.testing.assert_equal(b['values'],[[30,30,21]])


def test_truncated_scan_reports_required_pixel_bytes_from_the_tiff_strip_table(tmp_path):
    import tifffile
    from repeat_p21_cambridge_score import missing_pixel_bytes
    path=tmp_path/'truncated.tif'
    tifffile.imwrite(path,np.arange(300*500,dtype=np.uint16).reshape(300,500))
    assert missing_pixel_bytes(path)==0
    size=path.stat().st_size
    with path.open('rb+') as image:image.truncate(size-21)
    assert missing_pixel_bytes(path)==21


def test_only_identical_truncated_bytes_on_two_archive_routes_support_source_missingness(tmp_path,monkeypatch):
    import io
    import tifffile
    from repeat_p21_cambridge_score import recover_short_frame,missing_pixel_bytes
    path=tmp_path/'native.tif'
    tifffile.imwrite(path,np.arange(300*500,dtype=np.uint16).reshape(300,500))
    complete=path.read_bytes()
    short=complete[:-31]
    path.write_bytes(short)
    monkeypatch.setattr('repeat_p21_cambridge_score.urlopen',lambda *args,**kwargs:io.BytesIO(short))
    evidence=recover_short_frame(path,'p21/test/native.tif')
    assert evidence['missing_pixel_bytes']==31
    assert len({c['url'] for c in evidence['archive']})==2
    monkeypatch.setattr('repeat_p21_cambridge_score.urlopen',lambda *args,**kwargs:io.BytesIO(complete))
    assert recover_short_frame(path,'p21/test/native.tif') is None
    assert missing_pixel_bytes(path)==0
    assert path.with_suffix('.truncated_transfer').read_bytes()==short
