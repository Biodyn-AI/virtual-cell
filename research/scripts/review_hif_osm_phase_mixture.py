"""Use independent phase-specific RNA and measured phase fractions to estimate the HIF1A genotype interaction."""
from pathlib import Path

import numpy as np

from forecast_hif_oxygen_rna import OUT
from score_benary_phase_balance import PHASES
from score_benary_single_cell import LABELS
from score_egf_convergence import panel_score
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha


def composition_shift(counts,cells,scales,treated,reference):
    # Cell fractions mix amounts per cell. Normalize each mixture by its expected whole-library loading.
    abundance=(np.asarray(counts)+.5)/cells
    library=np.asarray(scales)/cells
    return float(np.log2((treated@abundance)/(treated@library) / ((reference@abundance)/(reference@library))))


def run():
    donor_path=RESULTS/"benary_target_excluded_phase_balance.json.gz"
    receiver=RESULTS/"osm_single_cell_author_phase.json.gz"
    model=RESULTS/"osm_egf_count_native_transfer.json.gz"
    donor=read_json(donor_path)
    cell=read_json(receiver)
    fit=read_json(model)["single"]["shHIF1A"]["all"]
    fractions={}
    for genotype in ("shSCR","shHIF1A"):
        fractions[genotype]={}
        for ligand in ("EGF","OSM"):
            counts=np.array([cell["cells_by_phase"][genotype+"_"+ligand][p] for p in PHASES])
            fractions[genotype][ligand]=counts/counts.sum()
    # Use the EGF-only arm of each frozen inhibitor pairing, with no treatment arm from that experiment.
    chosen=[donor["regimes"]["MEK"]["clocks"][0],donor["regimes"]["PI3K"]["clocks"][1]]
    require([v["conditions"][0] for v in chosen]==["20h","30h"] and all(v["common_phases"]==list(PHASES) for v in chosen),
            "Lost three-phase support in independent controls")
    groups=[]
    for study in chosen:
        time=study["conditions"][0]
        for rep in (0,1):
            n=np.asarray(donor["assignments"]["target_excluded"]["counts"])[rep,LABELS.index(time)]
            scales=np.asarray(study["size_factors"])[rep,0]
            counts={g:np.array([row["by_phase"][p]["counts"][rep][0] for p in PHASES])
                    for g,row in study["observations"].items()}
            groups.append((rep,time,n,scales,counts))
    scr=cell["reports"]["shSCR"]["all"]["genes"]
    knock=cell["reports"]["shHIF1A"]["all"]["genes"]
    roster=sorted(set(scr)&set(knock)&set(fit["genes"]))
    corrections={}
    supported=[]
    for gene in roster:
        usable=all(gene in record[-1] for record in groups)
        if usable:
            usable=min(sum(record[-1][gene] for record in groups))>=10
        deltas=[]
        if usable:
            supported.append(gene)
            for rep,time,n,scale,counts in groups:
                shifts={c:composition_shift(counts[gene],n,scale,f["OSM"],f["EGF"]) for c,f in fractions.items()}
                deltas.append(dict(replicate=rep+1,time=time,counts=counts[gene].tolist(),donor_cells=n.tolist(),scale=scale.tolist(),
                                   per_context=shifts,interaction=shifts["shHIF1A"]-shifts["shSCR"]))
        corrections[gene]=deltas
    summaries={}
    history=read_json(OUT)["historical"]
    for group,selected in (("all",roster),("donor_qualified",supported)):
        interaction={g:[knock[g]["observed"][0]-scr[g]["observed"][0]] for g in selected}
        obs={g:knock[g]["observed"] for g in selected}
        native={g:fit["genes"][g]["predicted"]["fragments10"] for g in selected}
        shifts={}
        total={"native":native}
        for rep in (None,1,2):
            name="phase" if rep is None else f"phase_rep{rep}"
            stored={g:[v["interaction"] for v in corrections[g] if rep is None or v["replicate"]==rep] for g in selected}
            shifts[name]={g:[float(np.mean(x)) if x else 0.] for g,x in stored.items()}
            total[name]={g:[native[g][0]+v[0]] for g,v in shifts[name].items()}
        summaries[group]=dict(total=panel_score(obs,total,history),interaction=panel_score(interaction,shifts,history))
    return dict(summaries=summaries,receiving_phase_fractions={g:{k:v.tolist() for k,v in fs.items()} for g,fs in fractions.items()},
                donor_qualified=supported,donor_profiles=corrections,input_sha256={p.name:sha(p) for p in (donor_path,receiver,model,OUT)},
                plan_sha256=sha(ROOT/"docs/HIF_OSM_CELL_CYCLE_MIXTURE_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__=="__main__":
    save(RESULTS/"hif_osm_external_phase_mixture.json.gz",run())
