"""Read nuclear counts and documented drug clocks from the two Granada studies."""
from datetime import datetime
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook

from death_benchmark_counts import SOURCE, checked

GUTU = ("Raw_Data_Time_Matters.zip", "ccbe303fb1ec2d7c3fc5036d785843f02045688c735a19e5dfd3ac3020f139bb")
ECTOR = {"Ector_U2OS": ("20240402_DR_U2OS_WT.xlsx", "388d9a305e1e7ed3ebab6c111852c2e047bf3c91d80010be9ab4713679388c2c"),
         "Ector_MCF10A": ("20221026_DR_MCF10A.xlsx", "629e54f8503afbf1f148568304de71185029eeef9b5d1b4670b360346a10aee3")}
DOSES = {"5FU": [100,50,25,12.5,6.25,3.13,1.56,.78,.39],
         "Cisplatin": [70,35,17.5,8.75,4.38,2.19,1.09,.55,.27],
         "Doxorubicin": [1,.5,.25,.13,.06,.03,.02,.01,.00391]}


def series(study, drug, dose, well, times, values):
    times, values = np.array(times, float), np.array(values, float)
    if np.any(np.diff(times)<=0) or np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError(f"Invalid count or clock: {study}, {well}")
    return dict(study=study, drug=drug, dose=float(dose), well=well, times=times, values=values)


def gutu(raw, clock_shift):
    runs = []
    names = ["041922_Dose_Response", "081122_Drug_Stability"]
    with ZipFile(checked(raw, GUTU)) as archive:
        for index, name in enumerate(names):
            book = load_workbook(BytesIO(archive.read(f"Data_toupload/Fig4_5/{name}.xlsx")), read_only=True, data_only=True)
            sheets = ["CellCount"] if index == 0 else [f"Plate{i}_CellCount" for i in (1,2,3)]
            for plate, sheet in enumerate(sheets):
                header, *rows = book[sheet].values
                times = np.array([r[1] for r in rows], float)
                gap = np.where(np.diff(times)>2.5)[0][0]
                if times[gap] != 15:
                    raise ValueError("Unexpected Gutu acquisition pause")
                times -= (times[gap] + times[gap+1]) / 2 + clock_shift
                for col, label in enumerate(header[2:],2):
                    pos = re.search(r'([B-G])(\d+)\)?$', label)
                    if not pos:
                        raise ValueError(label)
                    row, column = pos.group(1), int(pos.group(2))
                    if column==2:
                        continue
                    if not index:
                        drug = {"B":"5FU","C":"5FU","D":"Cisplatin","E":"Cisplatin","F":"Doxorubicin","G":"Doxorubicin"}[row]
                    else:
                        # Published Fig. 4 plate layout: B/C/D and E/F/G are 48/24/0 h aged drug.
                        if row not in ("D","G"):
                            continue
                        drug = [("5FU","Cisplatin"),("Doxorubicin","5FU"),("Cisplatin","Doxorubicin")][plate][row=="G"]
                    dose = DOSES[drug][column-3]
                    runs.append(series("Gutu_stability" if index else "Gutu_dose",drug,dose,
                                       f"{sheet}:{row}{column}",times,[r[col] for r in rows]))
            book.close()
    return runs


def ector(raw):
    runs = []
    for study, spec in ECTOR.items():
        book=load_workbook(checked(raw, spec),read_only=True,data_only=True)
        for sheet in ("CellNr_1","CellNr_2"):
            rows = iter(book[sheet].values)
            preamble=[]
            for header in rows:
                if header[0]=="Date Time":
                    break
                preamble.append(str(header[0]))
            if not any("Nucleus Count (Per Image)" in text for text in preamble):
                raise ValueError("Unexpected Ector measurement")
            rows=[r for r in rows if isinstance(r[0],datetime)]
            if study=="Ector_U2OS":
                times=[(r[0]-datetime(2024,4,3,12)).total_seconds()/3600 for r in rows]
            else:
                times=[r[1] for r in rows]
            for col,v in enumerate(header):
                if not isinstance(v,str) or "Std Dev" in v:
                    continue
                hit=re.search(r'(5-?FU|Doxorubicin|Cisplatin) ([\d.eE+-]+) µM',v)
                if hit:
                    drug,dose=hit.groups()
                    runs.append(series(study,drug.replace("-",""),dose,f"{sheet}:{col}",times,[r[col] for r in rows]))
        book.close()
    return runs


def stanford(raw):
    book=load_workbook(checked(raw, SOURCE["U2OS"]),read_only=True,data_only=True)
    rows=iter(book["Pass QC"].values)
    head=next(r for r in rows if r[0] in ("Compound","Compound Name"))
    block=[i for i,v in enumerate(head) if v=="phenotypic_Marker"][-1]
    count=block-2
    times=np.array(head[block+1:block+1+count],float)
    curves=[]
    for r in rows:
        if r[block]!="mKate2+":
            continue
        name=str(r[0]).lower()
        if any(k in name for k in ("doxorubicin","adriamycin","cisplatin","cisplatinum","fluorouracil","5-fu","fluorouracile","dmso","control")):
            continue
        y=np.array(r[block+1:block+1+count],float)
        if np.isfinite(y).all() and min(y)>=0:
            curves.append(y)
    book.close()
    return times,np.array(curves)
