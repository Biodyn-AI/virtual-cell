"""Study 809. Offline technical enrollment of exactly 32 predesignated libraries."""
from hashlib import sha256
import json
from pathlib import Path

from scripts import systems_redistribution_inhibitors as previous
from scripts.systems_redistribution_design import REPO, checked, manifest, require


ROOT = previous.ROOT.with_name('2026-12-18-systems-redistribution-selected')
PLAN = '6c035f6f6e0d2a965a9f9781215b78b84cb146c5aec26ca41743a6cd6c9b411b'
PRIOR = '2cc6c41e471673b96c1f95bc63646e2fcc14ef42c63a44520fe7f02706acd0ab'
ARCHIVE = 'ab7dd38b3c1b73c3f750b9af3089ec2096d304f29dfce8ea5c7342d955245110'


def location(row):
    """Check the predeclared index schedule independently of the title-based assignment."""
    site,offset = row['site'],row['rep']-1
    treated,poly = row['arm']=='treated',row['fraction']=='poly'
    if site=='NYU':
        # GEO registered the controls first, but the file puts SBI-756 first.
        return 4849751+4*(not poly)+2*treated+offset, 5+4*(not treated)+2*(not poly)+offset
    step = 12*(site=='MontrealD')+6*treated+2*offset+poly
    return 9986624+step,30+step


def restrict(original,sources,roster):
    require(original.keys()==previous.SITES.keys() and len(roster)==32,'Unexpected panels')
    for key in ('gsm','experiment','biosample'):
        require(len({r[key] for r in roster})==32,'Repeated library')
    sites = {}
    seen = set()
    for site,n in previous.SITES.items():
        old,ny = original[site],site=='NYU'
        source = sources['NYU' if ny else 'Montreal']
        name = source['url'].rsplit('/',1)[1]
        require(list(old['files'])==[name] and old['status']==('unresolved' if ny else 'ready')
                and old['unmatched_columns']==([1,2,3,4] if ny else [])
                and old['annotations']==([0,13] if ny else list(range(6)))
                and all(old[key]==source[key] for key in ('series','project','lab','platform')),
                'Unexpected source or original review')
        note = old['files'][name]
        header = note['header']
        require(all(note[k]==source[k] for k in ('url','size','modified'))
                and sha256(('\t'.join(header)+'\n').encode()).hexdigest()==note['header_sha256']
                and len(set(header))==len(header)==(14 if ny else 66),'Invalid table')
        if ny:
            require(not old['samples'] and header[1:5]==previous.EXTRAS,'Unresolved NYU source changed')
        else:
            require(not old['selected_mapping'],'Unexpected alternate assignments')
        chosen = old['selected_mapping'] if ny else old['samples']
        previous.balance(chosen,n)
        labels = previous.nyu_label if ny else previous.montreal_label
        mapped = old['all_columns']
        require(mapped.keys()==source['runs'].keys()
                and set(mapped.values())==set(range(5,13) if ny else range(6,66)),'Incomplete coverage')
        for gsm,i in mapped.items():
            require(header[i]==labels(source['runs'][gsm]['sample_title'],source['filenames'][gsm]),
                    'Ambiguous technical assignment')
        enrolled = {r['gsm']:r for r in roster if r['site']==site}
        previous.balance(list(enrolled.values()),n)
        selected = {}
        for match in chosen:
            gsm = match['gsm']
            require(gsm in enrolled,'Unexpected GSM')
            row = enrolled[gsm]
            accession,index = location(row)
            previous.check_sample(row,source)
            run = source['runs'][gsm]['run_accession']
            require(gsm==f'GSM{accession}' and mapped[gsm]==index and run not in seen
                    and match==dict(row,run=run,column=index,file=name,label=header[index],
                                    alias=source['filenames'][gsm]),'Selected identity changed')
            seen.add(run)
            selected[gsm] = index
        excluded = sorted(set(range(len(header)))-set(selected.values())-set(old['annotations']))
        require(len(excluded)==(4 if ny else 48) and (not ny or excluded==[1,2,3,4]),'Unfixed exclusion')
        sites[site] = {k:old[k] for k in ('series','project','platform','lab','units','files','annotations')}
        sites[site].update(status='ready',original_status=old['status'],samples=chosen,
                           selected_columns=selected,excluded_columns=excluded)
    require(len(seen)==32 and sites['MontrealC']['files']==sites['MontrealD']['files'],'Cohort mismatch')
    return sites


def issue():
    checked(REPO/'docs/repeat_systems_redistribution_selected_plan.md',PLAN)
    checked(ROOT/'plan.md',PLAN)
    for name,pin in manifest(previous.ROOT/'SHA256SUMS',ARCHIVE).items():
        checked(previous.ROOT/name,pin)
    ledger = checked(previous.ROOT/'issued/issued.json',PRIOR)
    checked(REPO/'results/systems_redistribution_inhibitors_issued.json',PRIOR)
    replay = previous.issue(previous.ROOT)
    require(ledger==(json.dumps(replay,indent=2,sort_keys=True,allow_nan=False)+'\n').encode(),
            'Original decision changed')
    sources,roster = previous.provenance(previous.ROOT)
    return dict(study=809,plan=PLAN,code=sha256(Path(__file__).read_bytes()).hexdigest(),
                prior=PRIOR,archive=ARCHIVE,column_base=0,sites=restrict(replay['sites'],sources,roster))


if __name__=='__main__':
    print(json.dumps(issue(),indent=2,sort_keys=True,allow_nan=False))
