"""Independently reconstruct isoform costs and compare paired finite simulations."""
from pathlib import Path
import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def average_cost(row):
    counts, lengths = row['sequence_read_counts'], row['sequence_lengths']
    observations = sum(counts.values())
    require(observations==row['resolved_reads']>0 and counts.keys()==lengths.keys(),'Incomplete resolved protein sequence counts')
    return {'ATP_to_AMP':sum(n*lengths[k] for k,n in counts.items())/observations,
            'GTP_to_GDP':sum(n*2*(lengths[k]-1) for k,n in counts.items())/observations}


def review():
    input_files={}
    def load(name):
        path=RESULTS/name;input_files[name]=sha(path);return read_json(path)
    structure=load('mcf10a_panel_isoforms.json.gz')['genes']
    runs={}
    for drug in ('mek','palbo'):
        canonical=load(f'MCF10A_kinase_{drug}_nine_tight.json.gz')
        for library in (1,2):
            label=f'rep{library}ENCSR813UIT'
            r,s=[load(f'isoform_kinase_{drug}_library{library}_{grade}.json.gz') for grade in ('tight','standard')]
            assert r['isoform_evidence']==s['isoform_evidence'] and r['isoform_evidence']['library']==label
            names=r['state_names']
            require(names==canonical['state_names']==s['state_names'] and r['minutes']==s['minutes']==canonical['minutes'],'Run mismatch')
            summaries={}
            for key,row in r['arms'].items():
                base=canonical['arms'][key];alt=s['arms'][key]
                a=np.asarray(row['metabolic_states']);b=np.asarray(base['metabolic_states']);other=np.asarray(alt['metabolic_states'])
                n=names.index('NTP');p=names.index('ATP')
                grade_error=np.max(abs(a[:,:28]-other[:,:28]));require(grade_error<1e-7,'Precision drift in metabolic stocks')
                require(np.min(a)>=0 and np.all(a[0,28:]==0) and np.allclose(a[0,:28],r['prepared_states'][:28],rtol=0,atol=1e-15),'Boundary state mismatch')
                np.testing.assert_allclose(a[1:,28:],b[1:,28:],rtol=1e-5,atol=0.)
                np.testing.assert_allclose(a[1:,28:],other[1:,28:],rtol=1e-5,atol=0.)
                for g in row['rna_log2_vs_vehicle']:
                    np.testing.assert_allclose(row['rna_log2_vs_vehicle'][g],base['rna_log2_vs_vehicle'][g],atol=1e-7,rtol=0.)
                gross={}
                for c in ('ATP_to_AMP','GTP_to_GDP'):
                    total_reference=total_mixture=0.
                    for idx, name in enumerate(names[28:],28):
                        g=name.removesuffix('_meter');cost=average_cost(structure[g]['libraries'][label])
                        np.testing.assert_allclose(row['chain_cost_mol'][g][c],a[:,idx]*cost[c],rtol=2e-14,atol=0.)
                        total_mixture+=row['chain_cost_mol'][g][c][-1]
                        total_reference+=base['chain_cost_mol'][g][c][-1]
                    gross[c]=dict(mixture_mol=total_mixture,reference_mol=total_reference,
                                  percent_change=100*(total_mixture/total_reference-1.))
                residual=max(v['max_abs_drift_M'] for v in row['audit']['conservation'].values())
                require(residual<1e-9,'Currency conservation failure')
                summaries[key]=dict(NTP_mM=1000*a[-1,n],reference_NTP_mM=1000*b[-1,n],ATP_mM=1000*a[-1,p],
                                    reference_ATP_mM=1000*b[-1,p],cost=gross,stock_grade_max_M=grade_error,
                                    max_conserved_drift_M=residual,max_birth_quadrature_relative=max(row['audit']['max_meter_relative_error'].values()))
            runs[f'{drug}_library{library}']=summaries
    return dict(runs=runs,source_sha256=input_files,reviewer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'isoform_kinase_cost_review.json.gz',review())
