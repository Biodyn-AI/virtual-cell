"""Release positively observed Hillis reporter pairs for independently qualified peptide sequences."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import log2
from pathlib import Path
import re
from statistics import mean, median
import subprocess
from xml.etree import ElementTree as ET

from audit_hillis_reporter_assignment import CHANNELS
from extract_myc_raw_spectra import arrays, cvs, reporter_levels
from score_hillis_native_myc import score_winners
from score_myc_raw_spectra import read_comet, protein_ids
from search_myc_raw_fraction import FROZEN, checksum

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"


def asset(name):
    with gzip.open(RESULTS/name,"rt") as f:
        return json.load(f)


def selected_control(accession):
    return int.from_bytes(sha256(accession.encode()).digest()[:8],"big")%16==0


def summarize(records, targets):
    peptide_sums=defaultdict(lambda:[0.,0.])
    accessions=defaultdict(set)
    for row in records:
        if min(row["treated"],row["mock"])<=0:
            continue
        seq=row["sequence"]
        if not re.fullmatch(r"[A-Z-]\."+seq+r"\.[A-Z-]",row["modified"]):
            continue
        gene=row["gene"]
        accession=row["accession"]
        accessions[gene].add(accession)
        amounts=peptide_sums[gene,accession,row["plex"],seq.replace("I","L")]
        amounts[0]+=row["treated"]
        amounts[1]+=row["mock"]
    per_protein=defaultdict(dict)
    for (gene,accession,plex,seq),(treated,mock) in sorted(peptide_sums.items()):
        if len(accessions[gene])==1:
            per_protein[gene].setdefault(plex,{})[seq]=treated/mock
    panels={}
    controls=defaultdict(dict)
    for gene,sites in per_protein.items():
        summaries={plex:dict(peptide_folds=folds,median_fold=median(folds.values()))
                   for plex,folds in sites.items()}
        if gene in targets:
            panels[gene]=summaries
        elif selected_control(next(iter(accessions[gene]))):
            for plex,summary in summaries.items():
                if len(summary["peptide_folds"])>=2:
                    controls[plex][gene]=summary["median_fold"]
    loading={plex:median(values.values()) for plex,values in controls.items() if values}
    eligible={}
    for gene,values in panels.items():
        observed={plex:s["median_fold"] for plex,s in values.items() if len(s["peptide_folds"])>=2}
        if len(observed)<2:
            continue
        corrected={plex:fold/loading[plex] for plex,fold in observed.items() if plex in loading}
        eligible[gene]=dict(plexes=observed,log2_fold=mean(map(log2,observed.values())),
                            loading_corrected_plexes=corrected,
                            loading_corrected_log2_fold=mean(map(log2,corrected.values())) if len(corrected)>=2 else None)
    return dict(panels=panels,eligible=eligible,loading_folds=loading,control_proteins=controls,
                ambiguous_multiple_accessions={g:sorted(a) for g,a in accessions.items() if len(a)>1})


def collect(folder,forecast,source_receipt):
    reader=folder/"reader/ThermoRawFileParser"
    database=folder/"human.fasta"
    if checksum(reader)!=FROZEN["reader"] or checksum(database)!=FROZEN["database"]:
        raise ValueError("Changed RAW reader or sequence database")
    labels=json.loads((RESULTS/"hillis_myc_reporter_assignment.json").read_bytes())["multiplexes"]
    mapped={k:v["assignment"]["fit"]["map"] for k,v in labels.items() if v["assignment"]["accepted"]}
    if set(mapped)!={"A","B","C"}:
        raise ValueError("Changed independent multiplex gates")
    genes={}
    with database.open() as f:
        for line in f:
            if line.startswith(">sp|") and " OX=9606 " in line:
                gene=re.search(r"\bGN=([^ ]+)",line)
                if gene:
                    genes[line.split()[0][1:]]=gene.group(1)
    winners={}
    for p in "ABCD":
        if checksum(folder/p/"masked.txt")!=source_receipt["searches"][p]["file_sha256"]["masked.txt"]:
            raise ValueError(f"Search winner file changed: {p}")
        winners.update({(p,scan):v for scan,v in read_comet(folder/p/"masked.txt").items()})
    judged,passed=score_winners(winners)
    if judged["MYC_winners"]!=source_receipt["MYC_winners"] or judged["spectrum_winners"]!=source_receipt["spectrum_winners"]:
        raise ValueError("Global masked search differs from its receipt")
    targets=set(forecast["eligible_genes"])
    selected=defaultdict(dict)
    for (p,scan),seq in passed.items():
        if p not in mapped:
            continue
        hit=winners[p,scan]
        proteins=protein_ids(hit)
        if len(proteins)!=1 or int(hit["protein_count"])!=1:
            continue
        identifier=next(iter(proteins))
        gene=genes.get(identifier)
        if not gene:
            continue
        accession=identifier.split("|")[1]
        if gene in targets or selected_control(accession):
            selected[p][scan]=dict(plex=p,scan=scan,sequence=seq,modified=hit["modified_peptide"],gene=gene,
                                   accession=accession,ions=int(hit["ions_matched"]),expectation=float(hit["e-value"]))
    records=[]
    for p in sorted(mapped):
        raw=folder/f"{p}.raw"
        if checksum(raw)!=source_receipt["searches"][p]["raw_sha256"]:
            raise ValueError(f"Native acquisition changed: {p}")
        with subprocess.Popen([str(reader),"-i="+str(raw),"-f=1","-s"],stdout=subprocess.PIPE) as converter:
            seen=set()
            for _,spec in ET.iterparse(converter.stdout,events=("end",)):
                if not spec.tag.endswith("}spectrum"):
                    continue
                scan=int(re.search(r"scan=(\d+)",spec.get("id")).group(1))
                if scan in selected[p]:
                    if int(cvs(spec)["MS:1000511"])!=2 or scan in seen:
                        raise ValueError("Invalid native MS2 lookup")
                    seen.add(scan)
                    observed=reporter_levels(*arrays(spec))
                    records.append(dict(**selected[p][scan],channels={c:observed[c] for c in CHANNELS},
                                        treated=observed[mapped[p]["24h EGF"]],mock=observed[mapped[p]["DMSO"]]))
                spec.clear()
            if converter.wait() or seen!=set(selected[p]):
                raise ValueError(f"Incomplete native reporter recovery for {p}")
    return records


def score_profiles(observed,profiles):
    summary={}
    for kind,key in (("raw","log2_fold"),("loading_corrected","loading_corrected_log2_fold")):
        rows={}
        for gene,outcome in observed["eligible"].items():
            y=outcome[key]
            if y is None:
                continue
            row={"observed_log2":y,"constant_error":abs(y)}
            for name,model in profiles.items():
                typical=model["stocks_nmol"]["18"][gene]
                pred=log2(typical["egf"][2]/typical["mock"][2])
                estimates=[log2(group[gene]["egf"][2]/v) for group in model["stocks_nmol"].values()
                           for v in group[gene]["mock"]]
                row[name]=dict(primary_log2=pred,absolute_error=abs(pred-y),preparation_and_mock_range=[min(estimates),max(estimates)])
            rows[gene]=row
        summary[kind]=dict(genes=rows,mean_absolute_error={
            k:mean((r["constant_error"] if k=="constant" else r[k]["absolute_error"]) for r in rows.values()) if rows else None
            for k in ["constant",*profiles]},gained_over_constant={
            k:sum(r["constant_error"]-r[k]["absolute_error"]>0.05 for r in rows.values()) for k in profiles})
    return summary


def save(path,payload):
    encoded=gzip.compress(json.dumps(payload,sort_keys=True,allow_nan=False,separators=(",",":")).encode(),mtime=0)
    if path.exists() and path.read_bytes()!=encoded:
        raise ValueError("Existing reporter evidence differs")
    path.write_bytes(encoded)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output-directory",type=Path,default=RESULTS,
                        help="Directory containing the masked sequence receipt and receiving the new reporter results")
    args=parser.parse_args()
    receipt_name="hillis_native_masked_sequence_receipt.json.gz"
    profiles={p:asset(f"hillis_panel_{p}_tight.json.gz") for p in ("flat90-pol2","mixed-cycle")}
    if profiles["flat90-pol2"]["eligible_genes"]!=profiles["mixed-cycle"]["eligible_genes"]:
        raise ValueError("Different whole-protein identities across models")
    receipt_path=args.output_directory/receipt_name
    with gzip.open(receipt_path,"rt") as handle:
        spectrum_receipt=json.load(handle)
    rows=collect(args.source,profiles["flat90-pol2"],spectrum_receipt)
    reported=args.output_directory/"hillis_native_qualified_reporters.json.gz"
    save(reported,dict(signature=checksum(receipt_path),spectra=rows))
    processed=summarize(rows,set(profiles["flat90-pol2"]["eligible_genes"]))
    save(args.output_directory/"hillis_multiprotein_scored.json.gz",dict(signature=checksum(reported),**processed,
          forecasts={p:checksum(RESULTS/f"hillis_panel_{p}_tight.json.gz") for p in profiles},scores=score_profiles(processed,profiles)))
