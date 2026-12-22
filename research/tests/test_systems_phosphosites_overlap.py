"""Projection tests. Toxic bytes outside identity and localization must be ignored."""
import zipfile

import numpy as np

from scripts import systems_phosphosites_overlap as coverage


def test_metadata_only(tmp_path):
    workbook=tmp_path/"synthetic.xlsx"
    strings=["Peptide","UniProt","Residue","AScore","M.ACT*G.K","Q","T3t"]
    sheet=b"""<worksheet><sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c>
    <c r="E1" t="s"><v>2</v></c><c r="G1" t="s"><v>3</v></c></row>
    <row r="2"><c r="A2" t="s"><v>4</v></c><c r="C2" t="s"><v>5</v></c>
    <c r="E2" t="s"><v>6</v></c><c r="F2"><v>\xff</v></c>
    <c r="G2"><v>61</v></c><c r="H2"><v>\xff</v></c></row>
    </sheetData></worksheet>"""
    with zipfile.ZipFile(workbook,"w") as archive:
        archive.writestr("xl/worksheets/sheet3.xml",sheet)
        archive.writestr("xl/sharedStrings.xml","<sst>"+"".join("<si><t>"+v+"</t></si>" for v in strings)+"</sst>")
    assert list(coverage.project(workbook))==[("M.ACT*G.K","Q","T3t",61.)]


def test_positions_and_dual_uniqueness():
    p=("M.ACIT*G.R","P","T5t",60.)
    seq={"P":"XACITGK"}
    assert coverage.site_of(p,seq,seq)==("P","T",5,"ACLTG")
    assert coverage.site_of((p[0],p[1],"T4t",60.),seq,seq) is None
    assert coverage.site_of(("M.ACIT*G*.R","P","T5tS6s",60.),seq,seq) is None
    assert coverage.site_of(p,seq,{"P":"ACITG"}) is None
    assert coverage.site_of(p,seq,{"P":"XACLTGK"}) is None


def test_ambiguous_peptide_repeats_are_not_unique():
    proteins={"P":"XAALSAYY", "Q":"TAAIS", "R":"MHMHM"}
    assert coverage.unique_peptides({"AALS","ALSAYY","MHM"},proteins)=={"ALSAYY":"P"}


def test_site_needs_nonself_present_driver_for_active_source():
    block=dict(site=np.array([0,0,1]), self_edge=np.array([True,False,False]),
               enzyme_node=np.array([1,-1,2]), enzyme_gene=np.array([0,1,2]),
               genes=np.array(["A","B","AKT1"]), operation=np.array([1,-1,1]),
               site_activity=np.array([0,-1]),site_conflict=np.array([True,False]),
               substrate_node=np.array([1,-1]),substrate_gene=np.array([0,1]),
               unconditional=np.array([True,True,True]))
    x=coverage.support(block)
    assert x[0]["source"] is False
    assert x[1]["driver"] and x[1]["source"] and not x[1]["both_nodes"]
