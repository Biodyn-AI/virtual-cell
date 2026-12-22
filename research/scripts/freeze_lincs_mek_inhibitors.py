"""Freeze MCF10A RNA trajectories at specified residual MEK catalytic activities."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from math import log2

from extract_lincs_level3_wells import FREEZE, HEADER, ROOT

DRUGS = {'PD0325901':('PD-0325901','BRD-K49865102'), 'selumetinib':('selumetinib','BRD-K57080016')}
RESIDUALS = [1.,.5,.1,.01,.001,0.]
MINUTES = [0,5,15,30,60,180,1440]


def registered_wells(metadata, original_plates, compounds, doses):
    registered = {}
    for key, (compound, identifier) in compounds.items():
        out = {}
        for plate, expected in original_plates.items():
            drug, vehicles = {}, []
            for i, p in enumerate(metadata['det_plate']):
                if p != plate or metadata['SM_Name'][i] not in (compound,'DMSO'):
                    continue
                if (metadata['CL_Name'][i] != 'MCF10A' or float(metadata['SM_Time'][i]) != expected['hours']
                    or metadata['SM_Time_Unit'][i] != 'h'):
                    raise ValueError('Unexpected registered condition')
                well = plate+':'+metadata['det_well'][i]
                if metadata['SM_Name'][i] == 'DMSO':
                    vehicles.append(well)
                else:
                    dose = str(float(metadata['SM_Dose'][i]))
                    if (dose in drug or metadata['SM_LINCS_ID'][i] != identifier
                        or metadata['SM_Dose_Unit'][i] != 'um'):
                        raise ValueError('Ambiguous dose or compound identity for '+well)
                    drug[dose] = well
            if set(vehicles) != set(expected['DMSO']) or set(drug) != {str(d) for d in doses}:
                raise ValueError('Missing matched DMSO wells or dose(s)')
            out[plate] = dict(hours=expected['hours'], DMSO=sorted(vehicles), drug=drug)
        registered[key] = out
    return registered


def forecast(header_file, tight):
    import libsbml
    import numpy as np
    from forecast_benary_single_cell import kinase_targets
    from simulate_egfr_kinase_block import background, solve, build_research_profile, LIGANDS, ConcentrationRHS, protein_weights

    source = (ROOT/'results/lincs_gefitinib_dose_forecast.json.gz').read_bytes()
    if sha256(source).hexdigest() != FREEZE:
        raise ValueError('Expected matched LINCS target registration')
    design = json.loads(gzip.decompress(source))
    with gzip.open(header_file,'rb') as src:
        head = [src.readline() for _ in range(14)]
        if src.read(1) or sha256(b''.join(head)).hexdigest() != HEADER:
            raise ValueError('Unexpected original header')
    metadata = {f[0].strip():f[13:] for f in (line.decode().rstrip('\r\n').split('\t') for line in head[2:])}
    plates = registered_wells(metadata, design['plates'], DRUGS, design['doses_uM'])
    genes = design['gene_to_entrez']
    xml,_ = build_research_profile(background(),'flat90-pol2',ROOT/'results')
    document = libsbml.readSBMLFromString(xml)
    model = document.getModel()
    targets = kinase_targets(model)['MEK']
    medium = {k:{'E':1.56,'INS':861.}.get(k,0.) for k in LIGANDS}
    rhs = ConcentrationRHS(xml,medium)
    rtol = 1e-9 if tight else 1e-7
    prepared = solve(rhs,rhs.initial_state,[0,1440],rtol).y[:,-1]
    weights, contributors = protein_weights(model,rhs.species)
    index = {g:rhs.species.index('m_'+g) for g in genes}
    by_activity = {}
    for retention in RESIDUALS:
        for key, rate in targets.values():
            rhs.roadrunner[key] = rate*retention
        states = solve(rhs,prepared.copy(),MINUTES,rtol).y
        abundances = {g:states[idx].tolist() for g,idx in index.items()}
        if any(min(v)<=0 or not np.all(np.isfinite(v)) for v in abundances.values()):
            raise ValueError('Nonpositive or missing mature RNA')
        signals = {name:(weights[name]@states).tolist() for name in ('ppERK','MYC')}
        signals.update({name+'_free_nM':states[rhs.species.index(name)].tolist() for name in ('ppERK','ppMEK','ppERKnuc','EIF4E')})
        by_activity[str(retention)] = dict(rna_nM=abundances, signals=signals)
    vehicle = by_activity['1.0']['rna_nM']
    for arm in by_activity.values():
        arm['rna_log2_vs_vehicle'] = {g:[log2(y/b) for y,b in zip(row,vehicle[g])] for g,row in arm['rna_nM'].items()}
    return dict(hours=design['hours'], doses_uM=design['doses_uM'], native_genes=design['native_genes'],
                persistent=design['persistent'], gene_to_entrez=genes, compounds=DRUGS, plates=plates,
                catalytic_sites=targets, minutes=MINUTES, residuals=RESIDUALS, central=.1,
                medium_nM=medium, conditioning_h=24, rtol=rtol, by_activity=by_activity,
                whole_protein_contributors={g:contributors[g] for g in ('MYC','ppERK')}, model_sha256=sha256(xml.encode()).hexdigest(),
                original_target_freeze_sha256=FREEZE, header_sha256=HEADER,
                plan_sha256=sha256((ROOT/'docs/LINCS_MEK_INHIBITOR_PROTOCOL.md').read_bytes()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('header',type=Path)
    cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    dest=ROOT/'results'/('lincs_mek_kinase_forecast_tight.json.gz' if args.tight else 'lincs_mek_kinase_forecast.json.gz')
    body=gzip.compress(json.dumps(forecast(args.header,args.tight),sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    if dest.exists() and dest.read_bytes()!=body:
        raise ValueError('Different MEK fold forecasts already saved')
    dest.write_bytes(body)
    print(sha256(body).hexdigest(),flush=True)
