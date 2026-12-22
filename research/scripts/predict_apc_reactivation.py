"""Predict a recorded six-hour APC/C reporter transition from a living daughter's trace prefix."""
import argparse
import json
from pathlib import Path

from apc_reactivation_forecast import ARMS,FRESH,NEW,PRIMARY,RULES,forecast
from cdk2_exit_source import SHEETS,SOURCE_SHA,paired_cells
from lineage_clock import load
from rb_independent_division import digest


def original_prefix(path,arm,cell,hour):
    from openpyxl import load_workbook
    if digest(path)!=SOURCE_SHA:
        raise ValueError("Expected the original Cornwell ED3a workbook")
    book=load_workbook(path,read_only=True,data_only=True)
    try:
        for ident,birth,mitosis,exit_hour,dhb,apc in paired_cells(book,SHEETS[ARMS.index(arm)]):
            if ident==cell:
                stop=round(5*(12+hour))+1
                return birth,dict(dhb=dhb[:stop],apc=apc[:stop],
                    no_recorded_fate=all(t is None or t>hour for t in (mitosis,exit_hour)))
    finally:
        book.close()
    raise ValueError("Cell ID was absent from this treatment")



def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit",type=Path)
    cli.add_argument("input",type=Path,help="Prefix JSON, or the original source workbook when specifying a cell ID")
    cli.add_argument("--arm",choices=[a for a in ARMS if a!="DMSO"],required=True)
    cli.add_argument("--hour",type=float,choices=NEW+FRESH+PRIMARY,required=True)
    source=cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--birth-hour",type=float,help="For a prefix JSON, the observed birth time relative to treatment")
    source.add_argument("--cell-id",type=int,help="Extract an example prefix and birth from the original workbook")
    cli.add_argument("--rule",choices=tuple(RULES),default="primary")
    a=cli.parse_args()
    try:
        if a.cell_id is None:
            birth,prefix=a.birth_hour,json.loads(a.input.read_text())
        else:
            birth,prefix=original_prefix(a.input,a.arm,a.cell_id,a.hour)
        out=forecast(load(a.fit)["fits"],a.rule,a.arm,a.hour,birth,prefix)
    except (ValueError,TypeError,KeyError) as exc:
        cli.error(str(exc))
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
