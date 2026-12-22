"""Forecast all 24 source-regulated RNA responses, with no assay reader."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import predict_dusp6_gse282654 as native
from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.rna_reporters import select_rna, rna_trace
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse


def main():
    inventory = (ROOT/native.REFERENCE).read_bytes()
    if sha256(inventory).hexdigest() != native.PINS[native.REFERENCE]:
        raise ValueError('Regulated gene inventory changed')
    source = (ROOT/native.SOURCE).read_text()
    fit = json.loads((ROOT/'results/dusp6_memory_candidate.json').read_bytes())
    revised = build_feedback_sbml(source,Dusp6Memory(**fit['parameters']))
    source_rows = json.loads(inventory)['inventory']
    names = [r['gene'] for r in source_rows]
    if len(names) != len(set(names)) or len(names) != 24:
        raise ValueError('Expected the entire pre-existing 24-gene panel')
    xml = ET.fromstring(source)
    compartments = {e.get('id'):e.get('compartment') for e in xml.iterfind('.//{*}species')}
    genes = []
    for r in source_rows:
        name = 'm_'+r['gene']
        if compartments[name] != r['RNA_compartment'] or r['transcription']['products'] != {name:1.}:
            raise ValueError('RNA identity mismatch')
        genes.append(dict(gene=r['gene'],compartment=compartments[name]))
    minutes = [0,15,40,90,180,300]
    seconds = np.array(minutes)*60.
    prior = json.loads((ROOT/'results/dusp6_gse69822_sealed_forecasts.json').read_bytes())
    report = dict(genes=genes, minutes=minutes, dose_nM=1.56, source_sha256=sha256(source.encode()).hexdigest(),
                  variant_sha256=sha256(revised.encode()).hexdigest(), gene_inventory_sha256=sha256(inventory).hexdigest(),
                  DUSP6_previously_seen=True, normalization='Within each gene and model relative to its own time zero',
                  numerical_comparisons={})
    for label,sbml in [('native',source),('revised',revised)]:
        rhs = ConcentrationRHS(sbml,{n:1.56 if n=='E' else 0. for n in LIGANDS})
        ids = select_rna(rhs.species,','.join(names))
        for grade,rtol in native.TOLERANCES.items():
            sol = integrate_sparse(rhs,seconds,relative_tolerance=rtol,absolute_tolerance=1e-12,jacobian_mode='fixed')
            if not sol['success'] or not sol['all_finite'] or not np.array_equal(sol['trajectory'][:,0],seconds):
                raise ValueError('RNA panel solve failed')
            states = sol['trajectory'][:,1:].T
            if grade=='standard':
                coarse = states.copy()
            else:
                error = float(np.max(abs(coarse-states)/(1e-9+1e-5*np.maximum(abs(coarse),abs(states)))))
                if error>1:
                    raise ValueError('Panel fails the full-state precision check')
                report['numerical_comparisons'][label] = error
                trace = rna_trace(states,ids,absolute_tolerance=1e-12)
                lower_precision = rna_trace(coarse,ids,absolute_tolerance=1e-12)
                if not np.allclose(trace['DUSP6']['own_initial_fold'], prior['native_fold' if label=='native'
                                   else 'closed_loop_fold'],rtol=1e-7,atol=1e-9):
                    raise ValueError('Previously frozen DUSP6 forecast mismatch')
                for gene in genes:
                    projected = trace[gene['gene']]
                    fold = projected['own_initial_fold']
                    if fold is not None:
                        other = lower_precision[gene['gene']]['own_initial_fold']
                        if min(fold) <= 0 or other is None or min(other)<=0 or np.max(abs(np.log2(np.array(fold)/other)))>0.001:
                            raise ValueError('RNA ratio fails precision comparison: '+gene['gene'])
                    else:
                        gene[label+'_fold_unavailable'] = 'zero native starting RNA'
                        gene[label+'_nM'] = projected['nM']
                    gene[label+'_fold'] = fold
                    gene[label+'_initial_nM'] = projected['nM'][0]
    with (ROOT/'results/gse69822_regulated_rna_forecasts.json').open('x') as f:
        json.dump(report,f,allow_nan=False,separators=(',',':'))
        f.write('\n')


if __name__=='__main__':
    main()
