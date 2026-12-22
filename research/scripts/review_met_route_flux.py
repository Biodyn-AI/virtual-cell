"""Reconcile the ten native route withdrawals, ligand effects and first-hour formation fluxes."""
from pathlib import Path
from audit_met_parallel_routes import PLAN,SCENARIOS,EXPECTED
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def review():
    files=[RESULTS/f'met_parallel_routing_{i}_tight.json.gz' for i in range(3)]
    complete={};common=None
    for p in files:
        src=read_json(p)
        identity=(src['model_sha256'],src['source_sha256'],src['plan_sha256'],src['reactions'],src['monitored_flux_reactions'])
        require(common is None or common==identity,'Incompatible withdrawal runs')
        require(not complete.keys()&src['scenarios'].keys(),'Repeated route withdrawal')
        common=identity;complete.update(src['scenarios'])
    require(set(complete)==set(SCENARIOS) and {g:set(v) for g,v in common[3].items()}==EXPECTED,'Incomplete scenarios')
    output={}
    for name,arms in complete.items():
        pools={};fluxes={}
        for pool in arms['HGF']['stock_nmol']:
            values={a:z['stock_nmol'][pool][-1] for a,z in arms.items()}
            delta={a:values[a]-values['vehicle'] for a in ('HGF','EGF')}
            pools[pool]=dict(stock_nmol=values,stimulated_excess_nmol=delta,relative_excess=delta['HGF']/delta['EGF'] if delta['EGF'] else None)
        for a in ('HGF','EGF'):
            source=arms[a]['cumulative_forward_nmol'];control=arms['vehicle']['cumulative_forward_nmol']
            delta={q:y-control[q] for q,y in source.items()}
            ras=sum(y for q,y in delta.items() if q.startswith('Ras_exchange_'))
            coarse=arms[a]['one_minute_integrals'];denom=sum(y for q,y in source.items() if q.startswith('Ras_exchange_'))
            fluxes[a]=dict(integral_nmol=source,minus_vehicle_nmol=delta,total_excess_Ras_exchange_nmol=ras,
                           ras_excess_shares={q:y/ras for q,y in delta.items() if q.startswith('Ras_exchange_') and abs(ras)>1e-15},
                           coarse_total_Ras_relative_difference=(sum(y for q,y in coarse.items() if q.startswith('Ras_exchange_'))-denom)/denom)
        output[name]=dict(one_hour=pools,integrated_flux=fluxes)
    old=read_json(RESULTS/'met_ras_catalysis_fit.json.gz')
    for name,scale in [('native','1.0'),('met_sos','0.0')]:
        require(abs(output[name]['one_hour']['ppERK']['relative_excess']-old['samples'][scale]['relative_excess'])<1e-5,'Failed original MET/SOS replay')
    return dict(scenarios=output,observed_Gross_relative_excess=old['observed_relative_excess'],
                integrations={p.name:sha(p) for p in files},reactions=common[3],monitored_flux=common[4],
                plan_sha256=sha(PLAN),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'met_parallel_routing_review.json.gz',review())
