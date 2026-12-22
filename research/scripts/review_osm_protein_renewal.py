"""Drive independent human protein replacement clocks with native translation flux after OSM."""
import argparse
from collections import defaultdict
import csv
import io
from math import isclose, isfinite, log
from pathlib import Path
import tarfile

import numpy as np

from fit_erk_rna_response import solve
from forecast_osm_native_proteins import OUT
from forecast_osm_stat3_rna import response
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_osm_native_proteins import SEAL
from simulate_mcf10a_osm import SWITCH,TIMES,native_model
from vhcell.preincubation import add_ligand_bolus
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PULSE="wellcomeopenres-3-15665-s0006.tgz"
PULSE_SHA="2460a68ceac8b96605c6a6adb008d95e95aa2342d9aa00421b684673d0b4cf85"


def renew(half, times, flux, initial):
    """Convolve linearly interpolated births and carry the surviving initial stock."""
    return initial*np.exp2(-np.asarray(times)/half) + response(half,times,flux)


def donor_times(directory, genes):
    path=directory/PULSE
    require(sha(path)==PULSE_SHA,"Changed physical pulse-SILAC table")
    output=defaultdict(list)
    with tarfile.open(path) as archive:
        member,=archive.getmembers()
        reader=csv.reader(io.TextIOWrapper(archive.extractfile(member)),delimiter="\t")
        header=next(reader)
        start=[i for i,label in enumerate(header) if label=="id"]
        require(len(start)==2,"Unresolved treatment fit blocks")
        for row in reader:
            gene=row[header.index("Gene")]
            if gene not in genes:
                continue
            fits={}
            for label,index in zip("AB",start,strict=True):
                fields=dict(zip(header[start[1]:],row[index:index+len(header[start[1]:])],strict=True))
                values={k:float(fields[k]) for k in ("half","half_err","tau","tau_err","offset","R2")}
                valid=(all(isfinite(x) for x in values.values()) and values["half"]>0 and values["half_err"]>0
                       and 0<values["tau"]<=72 and 0<values["tau_err"]<12 and values["offset"]>0
                       and isclose(values["half"],values["tau"]*log(2),rel_tol=2e-5))
                fits[label]=dict(usable=valid,**values)
            output[gene].append(dict(accession=row[header.index("Protein")],fits=fits))
    return {g:rows[0] for g,rows in output.items() if len(rows)==1}


def sample_flux(cell, signal, times, indices):
    curves={g:[] for g in indices}
    for seconds in np.asarray(times)*60:
        cell.roadrunner.model.setTime(float(seconds))
        cell.roadrunner.model.setFloatingSpeciesConcentrations(signal.sol(seconds))
        rates=np.asarray(cell.roadrunner.model.getReactionRates())
        for g,ix in indices.items():
            curves[g].append(float(rates[ix].sum()))
    return {g:np.asarray(v) for g,v in curves.items()}


def run(directory):
    require(sha(OUT)==SEAL,"Changed whole-protein identity")
    stocks=read_json(OUT)
    native_path=RESULTS/"osm_native_finite_tight.json.gz"
    native=read_json(native_path)
    valid={v["gene"]:v for v in stocks["observable_certificates"].values() if v["eligible"]}
    donors=donor_times(directory,valid)
    _,xml,_,_=native_model()
    cell=ConcentrationRHS(xml,dict.fromkeys(LIGANDS,0.))
    rx=list(cell.roadrunner.model.getReactionIds())
    indices={g:[rx.index(name) for name in valid[g]["translation_sources"]] for g,study in donors.items()
             if any(v["usable"] for v in study["fits"].values())}
    prepared=solve(cell,cell.initial_state,[0,1080],1e-9,dense=True)
    clock=np.arange(0,1080.1,2.5)
    prep_flux=sample_flux(cell,prepared,clock,indices)
    basal={g:flux[0] for g,flux in prep_flux.items()}
    require(min(basal.values())>0,"Zero initial gross translation")
    output={}
    worst=0.
    for arm,egf,osm in (("PBS",0,0),("OSM",0,1),("EGF",1.56,0),("EGF_OSM",1.56,1)):
        cell.roadrunner[SWITCH]=osm
        initial=add_ligand_bolus(cell.species,prepared.y[:,-1],"E",egf)
        signal=solve(cell,initial,TIMES,1e-9,dense=True)
        post=np.arange(0,1440.1,2.5)
        flux=sample_flux(cell,signal,post,indices)
        arm_values={}
        for g,target in indices.items():
            original=np.array(native["arms"][arm]["rna_nM"][g])
            require(np.max(abs(np.log2(signal.y[cell.species.index("m_"+g)]/original)))<1e-6,"RNA failed full-model replay")
            arm_values[g]={}
            for block,fit in donors[g]["fits"].items():
                if not fit["usable"]:
                    continue
                half=fit["half"]*60
                samples={}
                for skip in (1,2):
                    old=renew(half,clock[::skip],prep_flux[g][::skip]/basal[g],1.)[-1]
                    curve=renew(half,post[::skip],flux[g][::skip]/basal[g],old)
                    samples[skip]=curve[np.searchsorted(post[::skip],TIMES)]
                worst=max(worst,float(max(abs(np.log2(samples[2]/samples[1])))))
                arm_values[g][block]=samples[1].tolist()
        output[arm]=arm_values
    require(worst<.002,"Time-sampled protein stocks failed resolution check")
    score_path=RESULTS/"osm_native_whole_protein_transfer.json.gz"
    previous=read_json(score_path)
    reports={}
    for comparison,clocks in previous["conditions"].items():
        arm,ctrl=comparison.split("_vs_")
        reports[comparison]={}
        for h,studies in clocks.items():
            i=TIMES.index(60*int(h))
            endpoints={}
            for name,check in studies.items():
                measures={}
                for block in ("A","B"):
                    ids=[g for g in check["genes"] if block in output[arm].get(g,{}) and (name!="McLean_TMT" or
                         previous["assays"][g]["TMT"][0]["accession"]==donors[g]["accession"])]
                    if not ids:
                        continue
                    observed={g:check["genes"][g]["observed"][0] for g in ids}
                    models={k:{g:check["genes"][g]["predicted"][k][0] for g in ids} for k in ("native_protein","native_RNA","constant")}
                    models["renewal"]={g:float(np.log2(output[arm][g][block][i]/output[ctrl][g][block][i])) for g in ids}
                    errors={k:float(np.mean([abs(observed[g]-values[g]) for g in ids])) for k,values in models.items()}
                    measures[block]=dict(n=len(ids),mae=errors,observed=observed,predictions=models)
                endpoints[name]=measures
            reports[comparison][h]=endpoints
    return dict(donors=donors,stocks=output,scores=reports,max_resolution_log2=worst,source_sha256=PULSE_SHA,
                full_stock_forecast=SEAL,native_sha256=sha(native_path),prior_receiving_sha256=sha(score_path))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"osm_human_protein_renewal_transfer.json.gz",run(cli.parse_args().directory))
