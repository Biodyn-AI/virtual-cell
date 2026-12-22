"""Map deposited MYC reporters to curated translation isoforms and the established cleavage motif."""
import argparse
import csv
from hashlib import sha256
from math import isfinite, log2
from pathlib import Path
from statistics import median

from compare_myc_study_platforms import region_summary
from score_flat90_transfer import RESULTS, read_json, require, save, sha

ISO_HASHES = {'1':'eea90641ac2662c65ad8e621b397c4c7ba4f5bb541b87d43d48b52bc8391aa19',
              '2':'5c401a28705f01de79a4d051b3eef8b62b857d923a22af7e869efabe3987571b',
              '3':'698cd78b30a973d37b91595e3e25068d4d1b0c06027b95ae8d4e7b6bec020f37'}
ARMS=('egf','tgf','osm','egf_tgf','egf_osm')


def membership(sequence, peptide):
    motif='PLVLKRC'
    if sequence.count(motif)!=1:
        raise ValueError('Expected one human calpain cleavage motif')
    if peptide not in sequence:
        return None
    if sequence.count(peptide)!=1:
        raise ValueError('Peptide does not have unique coordinates')
    # Cleavage is after the K in PLVLK|RC. Express positions in source one-based coordinates.
    cut=sequence.index(motif)+5
    start=sequence.index(peptide)+1
    end=start+len(peptide)-1
    zone='N retained' if end<=cut else 'C distal' if start>cut else 'spans cleavage'
    return dict(start_1based=start,end_inclusive=end,cleavage_lysine_1based=cut,classification=zone)


def temporal_ratios(row):
    # Temporal changes in each channel keep the vehicle trajectory visible in its own right.
    contrasts={}
    for arm in ('pbs',*ARMS):
        early,late=row[f'{arm}_1hr'],row[f'{arm}_24hr']
        fold=None if 'NA' in (early,late) else float(late)/float(early)
        require(fold is None or isfinite(fold) and fold>0,'Invalid longitudinal reporter contrast')
        contrasts[f'{arm}_24over1']=fold
    return contrasts


def measure(source, matrix):
    reference=read_json(RESULTS/'myc_mclean_tmt_24h.json')
    check=read_json(RESULTS/'myc_ms2_interference.json')
    require(sha(matrix)==reference['files']['peptides']['sha256'],'Changed proteomics matrix')
    seq={}
    for iso,digest in ISO_HASHES.items():
        path=source/f'iso{iso}.fasta'
        require(sha(path)==digest,'Changed UniProt isoform')
        lines=path.read_text().splitlines()
        require(lines[0].startswith(f'>sp|P01106-{iso}|'), 'Wrong isoform accession')
        seq[iso]=''.join(lines[1:])
    require(seq['2'][29]=='D' and seq['1']==seq['2'][15:] and seq['3']==seq['2'][:10]+seq['2'][11:],
            'Reference sequence or antibody immunogen numbering changed')
    panel={}
    with matrix.open(newline='') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['ProteinID']!='P01106':
                continue
            peptide=row['Peptide']
            require(peptide in check['peptides'] and peptide not in panel,'Unexpected peptide assignment')
            positions={iso:membership(s,peptide) for iso,s in seq.items()}
            p=positions['2']
            require(p and p['start_1based']==int(row['Start']) and p['end_inclusive']+1==int(row['End']),
                    'Deposited coordinates disagree with canonical reference')
            ratios=temporal_ratios(row)
            for arm in ARMS:
                for h in (1,24):
                    numerator,denominator=row[f'{arm}_{h}hr'],row[f'pbs_{h}hr']
                    fold=None if 'NA' in (numerator,denominator) else float(numerator)/float(denominator)
                    require(fold is None or isfinite(fold) and fold>0,'Invalid reporter intensity')
                    ratios[f'{arm}_{h}h']=fold
            require(ratios['egf_24h']==check['peptides'][peptide]['late_fold'],'EGF summary mismatch')
            panel[peptide]=dict(isoforms=positions,ratios=ratios,max_probability=float(row['MaxPepProb']))
    require(set(panel)==set(check['peptides']),'Missing MYC spectra')
    reports={}
    for name in next(iter(panel.values()))['ratios']:
        dist=[]
        retained={}
        for peptide,r in panel.items():
            pos=r['isoforms']['2']
            fold=r['ratios'][name]
            if fold is None:
                continue
            if pos['classification']=='C distal':
                dist.append((pos['start_1based'],pos['end_inclusive']+1,log2(fold)))
            elif pos['classification']=='N retained':
                retained[peptide]=fold
        grouped=region_summary(dist) if dist else None
        reports[name]=dict(retained=retained,distal_peptides=len(dist),
                           distal_equal_peptide_fold=2**median([d[2] for d in dist]) if dist else None,
                           distal_regions=grouped,retained_over_distal_regions={p:f/grouped['region_equal_weight_fold']
                           for p,f in retained.items()} if grouped else {})
    return dict(isoform_sequence_sha256=ISO_HASHES,isoform_lengths={k:len(s) for k,s in seq.items()},
                cleavage_lysines={k:s.index('PLVLKRC')+5 for k,s in seq.items()},peptide_sha256=sha(matrix),
                cst5605_immunogen_center=dict(canonical_position=30,residue=seq['2'][29]),
                peptides=panel,conditions=reports,scorer_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('abundance_peptide_matrix',type=Path)
    args=p.parse_args()
    save(RESULTS/'myc_measured_proteoform_regions.json.gz',measure(args.source,args.abundance_peptide_matrix))
