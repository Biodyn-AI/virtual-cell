"""Study 864. Synthetic public records, no web calls and no real expression profiles."""
from email.message import Message
from io import BytesIO
from types import SimpleNamespace
import pytest
import numpy as np
from scripts import systems_array_reference as array
from scripts import systems_array_reference_verify as independent


def metadata():
    fields = dict(title="mammary_gland_10", description="mammary_gland_10",
                  source_name_ch1="mammary_gland0", type="RNA", molecule_ch1="total RNA",
                  platform_id="GPL570", series_id="GSE3526", organism_ch1="Homo sapiens",
                  taxid_ch1="9606", channel_count="1", status="Public on Mar 30 2006",
                  characteristics_ch1="Normal tissue", data_processing="RMA", data_row_count="54613")
    return {k:[v] for k,v in fields.items()}


def test_mammary_label_and_anomaly():
    assert array.sample(metadata()) == ("mammary_gland_10", "mammary gland")
    fields=metadata()
    fields["source_name_ch1"]=["mammary_gland"]
    assert array.sample(fields)[1]=="mammary gland"


@pytest.mark.parametrize("key,wrong",[
    ("platform_id","GPL1"),("series_id","GSE22"),("characteristics_ch1","Treated"),
    ("treatment_protocol_ch1","exposure"),("growth_protocol_ch1","culture"),
    ("data_processing","MAS5"),("source_name_ch1","other"),("description","gland_2"),
    ("organism_ch1","unknown"),("status","Private"),("data_row_count","1")])
def test_ineligible_source(key,wrong):
    fields=metadata()
    fields[key]=[wrong]
    with pytest.raises(ValueError):
        array.sample(fields)


SOURCE = (b'!Series_geo_accession\t"GSE3526"\n!Sample_title\t"heart_2"\t"mammary_gland_10"\n'
          b'!Sample_platform_id\tGPL570\tGPL570\n!Sample_geo_accession\tGSM2\tGSM1\n'
          b'!series_matrix_table_begin\n"ID_REF"\t"GSM2"\t"GSM1"\n'
          b'"1_at"\t-0.1\t1.5\n"2_at"\t2e-2\t0\n"3_x_at"\tbad\tNA\n!series_matrix_table_end\n')
SAMPLES = {"GSM1": ("mammary_gland_10", "mammary gland"), "GSM2":("heart_2","heart")}
KEYS = {"1_at","2_at","3_x_at","control"}
MAP = {"1_at":0, "2_at":2}


def test_matrix_order_no_filter_and_no_excluded_numeric_parse():
    packet = array.table(BytesIO(SOURCE), SAMPLES, KEYS, MAP, 3)
    assert packet["samples"].tolist()==["GSM2","GSM1"]
    assert packet["sample_tissue"].tolist()==["heart","mammary gland"]
    assert packet["probe_id"].tolist()==["1_at","2_at"]
    np.testing.assert_array_equal(packet["rma"],[[-.1,1.5],[.02,0]])


@pytest.mark.parametrize("old,new",[
    (b"GSE3526",b"GSE2"),(b"GPL570",b"GPL1"),(b"heart_2",b"other"),
    (b"GSM1",b"GSM2"),(b'"GSM2"',b'"GSM1"'),(b"!Sample_title",b"!Sample_other"),
    (b'1_at',b'control'),(b'1_at',b'2_at'),(b'3_x_at',b'foreign'),
    (b'1.5',b''),(b'1.5',b'NaN'),(b'1.5',b'inf'),(b'1.5',b'1e999'),
    (b'1.5',b'1_5'),(b'1.5',b'2\t2'),(b'!series_matrix_table_end',b''),
    (b'!series_matrix_table_end',b'!series_matrix_table_end\nextra')])
def test_matrix_integrity(old,new):
    with pytest.raises(ValueError):
        array.table(BytesIO(SOURCE.replace(old,new)), SAMPLES, KEYS, MAP, 3)


def test_wrong_length():
    with pytest.raises(ValueError):
        array.table(BytesIO(SOURCE),SAMPLES,KEYS,MAP,4)


def test_probe_spread_and_tissue_variability_are_distinct():
    packet=dict(probe_id=np.array(["1_at","2_s_at","3_at"]),atlas_index=np.array([0,0,2]),
                rma=np.array([[0,0,2],[4,2,6],[1,1,7]],float),
                sample_tissue=np.array(["b","a","b"]))
    profiles=array.summarize(packet,np.array(["A","B","C"]),np.array(["1","2","3"]))
    assert profiles["tissues"].tolist()==["a","b"]
    np.testing.assert_array_equal(profiles["n_samples"],[1,2])
    np.testing.assert_array_equal(profiles["probe_count"],[2,0,1])
    np.testing.assert_array_equal(profiles["standard_count"],[1,0,1])
    np.testing.assert_array_equal(profiles["rma"],[[1,3],[np.nan,np.nan],[1,4]])
    np.testing.assert_array_equal(profiles["spread"],[[1,2],[np.nan,np.nan],[0,0]])
    np.testing.assert_array_equal(profiles["variability"],[[0,1],[np.nan,np.nan],[0,3]])
    independent.check_profiles(packet,profiles)
    profiles["spread"][0,0]+=.001
    with pytest.raises(ValueError):
        independent.check_profiles(packet,profiles)


def test_split_midrank_with_missing_and_ties():
    x=np.array([[1.,2.],[1,0],[3,1],[np.nan,np.nan],[2,4]])
    expected=np.array([[1/3,5/6],[1/3,1/6],[5/6,1/2],[np.nan,np.nan],[2/3,1.]])
    np.testing.assert_array_equal(array.percentiles(x,[0,1,2,3]),expected)
    x[-1]=[-9,9]
    np.testing.assert_array_equal(array.percentiles(x,np.arange(5)!=4)[:4],expected[:4])


@pytest.mark.parametrize("indices",[[0,0],[1,0],[-1],[3],[0.2],[],[True,False]])
def test_bad_partition(indices):
    with pytest.raises(ValueError):
        array.percentiles(np.array([[0.],[1.],[2.],[np.nan]]),indices)


def response():
    meta=Message()
    meta["Content-Length"]=str(array.SIZE)
    meta["Last-Modified"]=array.MODIFIED
    return SimpleNamespace(status=200,url=array.URL,headers=meta)


def test_preflight_transport():
    array.check_headers(response())
    for key in ["Content-Length","Last-Modified","Content-Range","Content-Encoding","Location"]:
        altered=response()
        altered.headers[key]="other"
        with pytest.raises(ValueError):
            array.check_headers(altered)
    for attr,val in [("url",array.URL+"x"),("status",206)]:
        altered=response()
        setattr(altered,attr,val)
        with pytest.raises(ValueError):
            array.check_headers(altered)
    with pytest.raises(ValueError):
        array.NoRedirect().redirect_request(None)


def test_independent_source_replay():
    from io import StringIO
    packet=array.table(BytesIO(SOURCE), SAMPLES, KEYS, MAP, 3)
    raw=SOURCE.decode()
    independent.check_source(StringIO(raw),packet,3)
    for wrong in [raw.replace("heart_2","lung_2"),raw.replace("1.5","2.5"),raw.replace("1_at","4_at")]:
        with pytest.raises(ValueError):
            independent.check_source(StringIO(wrong),packet,3)


def test_independent_probe_mapping():
    annotations=["ID\tGene ID\tGene symbol\n","1_at\t1\tX\n","2_s_at\t2\tY\n",
                 "3_at\t3\tZ\n","4_at\t1\tA\n","5_x_at\t1\tX\n","6_at\t3\tB\n",
                 "!platform_table_end\n"]
    def locus(symbol,entrez,alias):
        return dict(symbol=symbol,entrez_id=entrez,alias_symbol=alias,prev_symbol="",status="Approved")
    symbols=[locus("X","1","A"),locus("Y","2","A"),locus("Z","3","B"),locus("U","2","X")]
    assert independent.mapping(["X","Y","Z"],symbols,annotations)=={"1_at":0,"3_at":2,"6_at":2}
