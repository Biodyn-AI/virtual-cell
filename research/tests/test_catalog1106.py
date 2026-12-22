from scripts.catalog1106 import geo_record, shared_records


def test_series_relations_not_ftp_paths():
    record, ids = geo_record("GSE123456", """!Series_title = Name
!Series_contact_institute = Clinic
!Series_sample_id = GSM8888
!Series_relation = SubSeries of: GSE123455
!Series_relation = BioProject: /bioproject/PRJNA9999
!Series_pubmed_id = 12345678
!Series_supplementary_file = ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE123nnn/GSE123456/
""")
    assert record["listed_samples"] == 1
    assert ids == {"GSE123456", "GSE123455", "GSM8888", "PRJNA9999", "PMID12345678"}


def test_group_sister_series_and_shared_samples():
    assert shared_records({"a": {"P", "S"}, "b": {"S", "P"}, "c": {"C"}}) == [
        {"studies": ["a", "b"], "links": ["P", "S"]}
    ]
