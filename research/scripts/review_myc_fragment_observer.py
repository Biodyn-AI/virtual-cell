"""Test a fragment-sensitive observer using consistent McLean channels and two Gross harvests."""
from math import isfinite, log2
from pathlib import Path
from statistics import median
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

CLOCKS=('p1','e1','p24','e24')


def transfer(upper,intact,late):
    require(all(isfinite(v[k]) and v[k]>0 for k in CLOCKS for v in (upper,intact))
            and upper['p1']==intact['p1']==1. and late>0,'Invalid four-channel assay profiles')
    denominator=intact['e24']-late*intact['p24']
    numerator=upper['e24']-late*upper['p24']
    upper_bound=min(upper[k]/intact[k] for k in CLOCKS)
    if abs(denominator)<1e-12:
        return dict(feasible=abs(numerator)<1e-12,identified=False,max_baseline_intact_fraction=upper_bound)
    k=numerator/denominator
    # Nonnegative fragment stocks imply c <= min(U/I). A finite antibody sensitivity requires c > k.
    feasible=k<upper_bound-1e-12
    row=dict(feasible=feasible,identified=True,k=k,max_baseline_intact_fraction=upper_bound,
             late_upstream_fold=upper['e24']/upper['p24'],late_distal_fold=intact['e24']/intact['p24'])
    if feasible:
        early=(upper['e1']-k*intact['e1'])/(upper['p1']-k*intact['p1'])
        replay=(upper['e24']-k*intact['e24'])/(upper['p24']-k*intact['p24'])
        require(abs(replay-late)<1e-9,'Late calibration failed')
        row.update(predicted_early=early,replayed_late=replay,min_baseline_intact_fraction=max(0.,k),
                   min_fragment_sensitivity=upper_bound/(upper_bound-k) if k>=0 else 0.,
                   max_baseline_fragment_fraction=1-max(0.,k))
    return row


def channel_median(profiles):
    require(bool(profiles),'Empty distal profile')
    return {k:2**median(log2(row[k]) for row in profiles) for k in CLOCKS}


def deposited_profile(r):
    early=r['egf_1h'];pbs=r['pbs_24over1'];late=pbs*r['egf_24h']
    require(abs(late/(early*r['egf_24over1'])-1)<1e-9,'Inconsistent deposited channel ratios')
    return dict(p1=1.,e1=early,p24=pbs,e24=late)


def review():
    region_file=RESULTS/'myc_measured_proteoform_regions.json.gz';gross_file=RESULTS/'myc_assay_contexts.json'
    raw_file=RESULTS/'myc_raw_primary_24fractions.json.gz';channel_file=RESULTS/'myc_mclean_tmt_24h.json'
    plan=ROOT/'docs/MYC_FRAGMENT_ASSAY_TRANSFER_PLAN.md'
    source=read_json(region_file);peptides=source['peptides']
    upper=deposited_profile(peptides['SESGSPSAGGHSKPPHSPLVLK']['ratios'])
    regions={}
    for region in source['conditions']['egf_24h']['distal_regions']['regions']:
        start,end=region['start'],region['end_exclusive']
        subset=[deposited_profile(p['ratios']) for p in peptides.values() if
                start<=p['isoforms']['2']['start_1based']<=p['isoforms']['2']['end_inclusive']<end
                and p['isoforms']['2']['classification']=='C distal']
        require(len(subset)==region['peptides'],'Changed overlapping distal peptides')
        regions[str(start)+'-'+str(end-1)]=channel_median(subset)
    profiles={'four_regions':channel_median(list(regions.values()))}
    for g in regions:
        profiles['omit_'+g]=channel_median([v for name,v in regions.items() if name!=g])
    mapping={r['sample']:r['channel'] for r in read_json(channel_file)['channels']}
    samples=['pbs_1hr','egf_1hr','pbs_24hr','egf_24hr']
    raw_profiles=[]
    for s in read_json(raw_file)['MYC']:
        require(s['region']=='distal' and s['q']<=.01 and s['peptide_q']<=.01,'Unqualified raw sensitivity')
        signal=s['raw_reporters'];base=signal[mapping[samples[0]]]
        vector={k:signal[mapping[label]]/base for k,label in zip(CLOCKS,samples)}
        profiles['scan_'+str(s['fraction'])+'_'+str(s['scan'])]=vector;raw_profiles.append(vector)
    require(len(raw_profiles)==5 and len(regions)==4,'Unexpected number of measurements')
    profiles['five_raw_peptides']=channel_median(raw_profiles)
    observed=read_json(gross_file)['gross_RPPA']['hours']
    pairs={'arm_medians':{t:observed[t]['fold_from_arm_medians'] for t in ('1','24')}}
    for rep in ('A','B','C'):
        pairs[rep]={t:observed[t]['paired_fold'][rep] for t in ('1','24')}
    results={}
    for name,distal in profiles.items():
        comparisons={}
        for rep,gross in pairs.items():
            fit=transfer(upper,distal,gross['24'])
            if fit['feasible'] and fit['identified']:
                fit['early_error_log2']=log2(fit['predicted_early']/gross['1'])
            comparisons[rep]=fit
        results[name]=dict(distal=distal,comparisons=comparisons)
    return dict(upper=upper,distal_regions=regions,gross_observations=pairs,profiles=results,
                source_sha256={p.name:sha(p) for p in (region_file,gross_file,raw_file,channel_file,plan,Path(__file__))})


if __name__=='__main__':
    save(RESULTS/'myc_two_clock_fragment_observer.json.gz',review())
