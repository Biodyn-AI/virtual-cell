"""Calibrate native half-time RNA production separately during the first and second ligand day."""
from pathlib import Path

import numpy as np

from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST,MINUTES,response
from score_egf_convergence import SEAL
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from score_osm_rna_transfer import SEAL as OSM_SEAL

OUT=RESULTS/"osm_egf_timed_production_forecast.json.gz"


def split_kernel(half,knots,driver,query,switch):
    grid=np.unique([*knots,*query,switch])
    require(0<switch<knots[-1] and min(query)>=0 and max(query)<=knots[-1],"Uncalibrated signal interval")
    before=grid[grid<=switch]
    after=grid[grid>=switch]
    stock=response(half,before,np.interp(before,knots,driver))
    carried=stock[-1]*np.exp2(-(after[1:]-switch)/half)
    late=response(half,after-switch,np.interp(after,knots,driver))
    i=np.searchsorted(grid,query)
    return np.r_[stock,carried][i],np.r_[np.zeros(len(before)-1),late][i]


def fit_day(offset,sensitivity,observed):
    gains=np.arange(-19,161)/20
    # Subtract the known surviving stock when estimating production during the second day.
    predicted=np.log2(1+offset+sensitivity*gains)
    losses=np.abs(predicted[:,None]-observed).mean(axis=1)
    return float(gains[np.lexsort((abs(gains),losses))[0]])


def run():
    require(sha(COMBINED)==SEAL and sha(FORECAST)==OSM_SEAL,"Changed original Gross calibrations")
    osm=read_json(FORECAST)
    egf=read_json(COMBINED)
    times=sorted(set(range(0,481))|set(egf["minutes"]))
    day1,day2=(times.index(t) for t in (1440,2880))
    genes={}
    for g,r in osm["genes"].items():
        measurements={"OSM":r["observed_log2"],"EGF":egf["genes"][g]["observed_EGF"]}
        fields={}
        for ligand,driver in (("OSM",osm["driver"]),("EGF",egf["measured_erk_driver"])):
            first,second=split_kernel(r["half_minutes"],MINUTES,driver,times,1440)
            obs=np.asarray(measurements[ligand])
            gain1=fit_day(0.,first[day1],obs[0]) if r["eligible"] else 0.
            gain2=fit_day(gain1*first[day2],second[day2],obs[1]) if r["eligible"] else 0.
            stock=1+gain1*first+gain2*second
            require(min(stock)>0,"Negative RNA stock")
            fields[ligand]=dict(gains=[gain1,gain2],log2=np.log2(stock).tolist())
        genes[g]=dict(eligible=r["eligible"],id=r["id"],**fields)
    return dict(minutes=times,genes=genes,historical=osm["historical"],upstream_sha256={FORECAST.name:OSM_SEAL,COMBINED.name:SEAL},
                plan_sha256=sha(ROOT/"docs/OSM_EGF_TIMED_PRODUCTION_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    save(OUT,run())
