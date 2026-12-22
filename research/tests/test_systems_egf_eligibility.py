"""Study 846. Artificial array metadata and annotations only."""
from types import SimpleNamespace
import pytest
from scripts import systems_egf_eligibility as egf


def sample(site):
    if site == "Cleveland":
        return dict(characteristics_ch1=["cell type: human mammary epithelial cells (HMEC)",
                                         "genotype/variation: wildtype", "treated with: 100 ng/mL EGF 4 h"],
                    title=["WT_EGF_rep2"], data_processing=["GenomeStudio quantile normalisation"],
                    source_name_ch1=["HMEC_WT_EGF"],
                    treatment_protocol_ch1=["overnight with or without 100 ng/mL EGF for 4 h."],
                    growth_protocol_ch1=["immortalized with human telomerase reverse transcriptase"])
    return dict(characteristics_ch1=["cell line: HaCaT", "forced expression: mock", "media: none",
                                     "media stimulation: none", "treatment: none", "treatment time: 4",
                                     "batch: 1999-02-28"],
                title=["CH_HaCaTvector_none_none_4hr_rep1"],
                source_name_ch1=["HaCaT cell line with mock forced over expression, grown in none, "
                                 "stimulated with none, treated with none"],
                data_processing=["fRMA normalization and removal of date effect estimated with a limma linear model"])


def test_disjoint_selection():
    assert egf.classify("Cleveland", sample("Cleveland")) == ("EGF", "", "rep2")
    assert egf.classify("Maryland", sample("Maryland")) == ("unstimulated", "1999-02-28", "rep1")


@pytest.mark.parametrize("site,field", [
    ("Cleveland", "genotype/variation: S276A-p65"), ("Cleveland", "treated with: 10 ng/mL IL-1 4 h"),
    ("Maryland", "forced expression: EGFR"), ("Maryland", "treatment: inhibitor"),
    ("Maryland", "treatment time: 8"), ("Maryland", "media stimulation: TNF"), ("Maryland", "media: serum")])
def test_exclude_off_contrast(site, field):
    row = sample(site)
    labels = row["characteristics_ch1"]
    idx = next(i for i, v in enumerate(labels) if v.startswith(field.split(":")[0] + ":"))
    labels[idx] = field
    assert egf.classify(site, row) is None


@pytest.mark.parametrize("site,field", [("Cleveland", "treatment_protocol_ch1"), ("Cleveland", "title"),
                                         ("Maryland", "data_processing"), ("Maryland", "source_name_ch1"),
                                         ("Maryland", "title")])
def test_cross_checks(site, field):
    row = sample(site)
    row[field] = ["conflict"]
    with pytest.raises(ValueError):
        egf.classify(site, row)


def test_duplicated_metadata():
    row = sample("Maryland")
    row["characteristics_ch1"].append("media stimulation: EGF")
    with pytest.raises(ValueError):
        egf.classify("Maryland", row)


def test_only_brief_records():
    record = "^SAMPLE = GSM1\n!Sample_geo_accession = GSM1\n!Sample_title = example\n"
    assert egf.records(record, "Sample")["GSM1"]["title"] == ["example"]
    for bad in (record * 2, record + "!sample_table_begin", record.replace("GSM1", "GSM2", 1),
                record + "ID_REF\tVALUE", record + "!Sample_geo_accession = GSM1"):
        with pytest.raises(ValueError):
            egf.records(bad, "Sample")


def test_exact_roster_and_date_support():
    roster = {"A": ("unstimulated", "1", "rep1"), "B": ("EGF", "1", "rep1"),
              "C": ("unstimulated", "2", "rep1"), "D": ("EGF", "2", "rep1")}
    egf.check_roster(roster, roster)
    broken = dict(roster, B=("EGF", "2", "rep1"))
    with pytest.raises(ValueError):
        egf.check_roster(broken, broken)
    with pytest.raises(ValueError):
        egf.check_roster(roster, dict(roster, E=roster["B"]))
    with pytest.raises(ValueError):
        egf.check_roster({"A": roster["A"], "B": roster["B"]}, {"A": roster["A"], "B": roster["B"]})


def test_distinct_labs_and_files():
    a = dict(institute="X", contributors=["A"], project="PRJNA1", ids=["GSM1"], files=["A.gz"])
    b = dict(institute="Y", contributors=["B"], project="PRJNA2", ids=["GSM2"], files=["B.gz"])
    egf.independence(a, b)
    for key in b:
        with pytest.raises(ValueError):
            egf.independence(a, {**b, key: a[key]})


@pytest.mark.parametrize("key", ["series_id", "platform_id", "organism_ch1", "molecule_ch1",
                                 "channel_count", "supplementary_file", "status"])
def test_metadata_consistency(key):
    fields = dict(series_id=["GSE73914"], platform_id=["GPL10558"], organism_ch1=["Homo sapiens"],
                  molecule_ch1=["total RNA"], channel_count=["1"], status=["Public on Apr 1"],
                  supplementary_file=["ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM123nnn/GSM123001/"
                                      "suppl/GSM123001_array.idat.gz"])
    assert egf.check_sample("GSM123001", fields, "GSE73914", "GPL10558") == "GSM123001_array.idat.gz"
    fields[key] = ["conflict"]
    with pytest.raises(ValueError):
        egf.check_sample("GSM123001", fields, "GSE73914", "GPL10558")


REF = SimpleNamespace(genes=("ONE", "TWO"), names={"HIST": {"ONE"}, "SHARED": {"ONE", "TWO"}},
                      entrez={"1": 0, "2": 1}, chromosome=("1", "Y"))
AFFY = ["^Annotation", "!Annotation_platform = GPL570", "!Annotation_platform_organism = Homo sapiens",
        "!platform_table_begin", "ID\tGene symbol\tGene ID", "10_at\tONE\t1", "11_s_at\tHIST\t1",
        "12_x_at\tTWO\t2", "13_at\tTWO\t1", "14_at\tSHARED\t1", "15_at\tONE\t1 /// 2",
        "16_at\t\t1", "17_at\tTWO\t2", "AFFX-control\tONE\t1", "18_at\t1\t1", "!platform_table_end"]


def test_all_eligible_probes_preserved():
    probes, reasons = egf.probe_map("GPL570", AFFY, REF)
    assert probes == {"10_at": 0, "11_s_at": 0, "17_at": 1}
    assert sum(reasons.values()) == 10
    illumina = [line.replace("GPL570", "GPL10558") for line in AFFY[:5]]
    illumina += ["ILMN_12\tONE\t1", "ILMN_A\tTWO\t2", "!platform_table_end"]
    assert egf.probe_map("GPL10558", illumina, REF)[0] == {"ILMN_12": 0}


@pytest.mark.parametrize("lines", [AFFY[:-1], AFFY + ["extra"], AFFY[:5] + AFFY[5:6] + AFFY[5:],
                                   AFFY[:5] + ["2_at\tONE"] + AFFY[5:], AFFY[:4] + AFFY[5:],
                                   AFFY[:1] + AFFY[2:], AFFY[:2] + AFFY[3:]])
def test_reject_ambiguous_platform_or_rows(lines):
    with pytest.raises(ValueError):
        egf.probe_map("GPL570", lines, REF)


def test_shared_axis_floor():
    assert egf.coverage({0, 1}, REF)["pass"] is False
    large = SimpleNamespace(chromosome=tuple(str(1 + i % 20) for i in range(10000)))
    assert egf.coverage(set(range(10000)), large)["pass"] is True
    assert egf.coverage(set(range(9999)), large)["pass"] is False
    large.chromosome = ("1",) * 9999 + ("unknown",)
    assert egf.coverage(set(range(10000)), large)["chromosomes"] == ["1"]
