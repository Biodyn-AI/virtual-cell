from io import BytesIO
from lxml import etree
import numpy as np
from repeat_turnover_16h_atlas115_measure import isotope_pair,confidence_cutoff,integrate_pairs,choose_windows


def test_native_tmt_modification_only_removes_the_isotope_shift():
    def hit(aa,mass,neutral):
        hit=etree.fromstring(f'<search_hit peptide="ACDE{aa}" calc_neutral_pep_mass="{neutral}"><modification_info><mod_aminoacid_mass position="5" mass="{mass}"/></modification_info></search_hit>')
        return isotope_pair(hit,2)
    for aa,light,heavy,delta in [('K',357.257895,365.272063,8.014199),('R',385.26404,395.272311,10.008269)]:
        a=hit(aa,light,1250.);b=hit(aa,heavy,1250.+delta)
        np.testing.assert_allclose(a,b,atol=1e-10)
        np.testing.assert_allclose(a[1]-a[0],delta/2,atol=1e-10)
    assert hit('K',143.7,1250.) is None


def test_target_decoy_threshold_uses_complete_ties_and_one_decoy_pseudocount():
    scores=[(1e-5,False)]*110+[(.01,True),(.01,False)]+[(.7,False)]*3
    assert confidence_cutoff(scores)==1e-5
    assert confidence_cutoff([(1e-5,False)]*8) is None


def test_exact_trapezoid_ignores_outside_window_and_pools_only_the_selected_peak():
    ident=[(42.,1e-3),(44.,.002),(130.,1e-2)]
    np.testing.assert_equal(choose_windows(ident),(32.,54.))
    time=[0,32,40,47,54,60]
    spectra=[(t,np.array([400.,500.,504.,700.]),np.array([.5,30.,10.,15.])) for t in time]
    area,n=integrate_pairs(np.array([32.]),np.array([54.]),np.array([[500.,504.]]),spectra)
    np.testing.assert_allclose(area,[[660.,220.]])
    np.testing.assert_equal(n,[4])


def test_native_silac_stream_recovers_known_old_fraction_from_real_format():
    import base64
    import gzip
    import zlib
    from repeat_turnover_16h_atlas115_measure import measure_file
    neutral=(500.-1.007276466621)*2
    hit=(f'<spectrum_query assumed_charge="2" retention_time_sec="40"><search_result>'
         f'<search_hit hit_rank="1" peptide="ACDEK" protein="sp|P1|AAA" num_tot_proteins="1" num_tol_term="2" calc_neutral_pep_mass="{neutral}">'
         '<search_score name="expect" value="0.000001"/></search_hit></search_result></spectrum_query>')
    psm=BytesIO(('<msms_pipeline_analysis xmlns="urn:pep">'+hit*110+'</msms_pipeline_analysis>').encode())
    def array(a,tag):
        block=base64.b64encode(zlib.compress(np.array(a,dtype='<f8').tobytes())).decode()
        return (f'<binaryDataArray><cvParam accession="{tag}"/><cvParam accession="MS:1000523"/>'
                f'<cvParam accession="MS:1000574"/><binary>{block}</binary></binaryDataArray>')
    fields=array([500.,504.0070995],'MS:1000514')+array([30.,10.],'MS:1000515')
    points=''.join(f'<spectrum><cvParam accession="MS:1000511" value="1"/><scan><cvParam accession="MS:1000016" value="{t}" unitName="second"/></scan>{fields}</spectrum>' for t in (31,40,49))
    survey=BytesIO(gzip.compress(('<mzML xmlns="urn:mz"><spectrumList>'+points+'</spectrumList></mzML>').encode()))
    b=measure_file(psm,survey,{'P1':'AAA'},{'AAA'},True)
    np.testing.assert_equal(b['sequence'],['ACDEK'])
    np.testing.assert_allclose(b['old_fraction'],[.75])
