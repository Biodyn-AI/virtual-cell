"""Portable paired error comparisons across the historical tests in studies 1003–1007."""
import csv
import gzip
import hashlib
import io
import json

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table


PINS = {
    'growth_signal_scores.json': '6718e0efbae76b5eebcbe687669d45baecefe5dc074bb68a09298602d8affc40',
    'citrate_disagreement_summary.csv.gz': '9532606c8cf9bcc5e2e4a7081cac29feab46ea5997d2e6b91a657364b1ebed86',
    'protein_distillation_scores.json.gz': '857bbea1512d731c0e48bdf32325f9888dd7a657376088670af41479942cd742',
    'compound_partners_checks.csv.gz': '0dcda3f7bcc9056c6d19c0b635bfdb476a3681a3787b1bd19fc5295e891b0bb3',
    'division_maturity_scores.json': '4a8c7d3627592bcbfdb80720b6c69f1f41f1974760fe6c9fedcccf575e90f19a',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode())) if '.csv' in name else json.loads(raw)


def protein():
    scores = source('protein_distillation_scores.json.gz')
    for site,contrasts in scores['sites'].items():
        for key,s in contrasts.items():
            nominee = key.removeprefix('previous/') if key.startswith('previous/') else 'distillation1005'
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field',
                    'distillation1005':'Controls'}.get(key.split('/')[0],selection)
            for draws,ci in s['absolute'].items():
                yield comparison(1005,nominee,key,kind,True,'participant bootstrap',
                                 draws=='65536',int(draws),selection,'Protein',site,'five visible',
                                 'rank MSE','participant',s['loss'],s['rival'],s['gain'],s['percent'],
                                 s['winner'],{k.replace('.',''):v for k,v in ci.items()})


def growth():
    name = 'signal'
    scores = source('growth_'+name+'_scores.json')
    study = scores['study']
    for code,panel in scores['panels'].items():
        site,scope = code.split('_')
        unit = 'pair, line, '+('experiment' if scope=='experiment' else 'date')
        for key,s in panel['groups'].items():
            selection = 'fixed' if 'fixed_ci' in s else 'reselected'
            kind = {'all':'Full field','previous':'Previous field','controls':'Controls',
                    'matched':'Comparable inputs','new_matched':'Comparable inputs'}.get(key)
            if not kind and key.endswith('_matched'):
                kind = 'Earlier comparable inputs'
            if key.endswith(str(study)):
                kind = 'Controls'
            for interval,draws in [('ci','draws'),('fixed_ci','fixed_draws')]:
                if interval in s:
                    yield comparison(study,name+str(study),key,kind or selection,scope=='date',
                                     'crossed '+interval,interval=='ci',panel[draws],selection,'Growth',
                                     {'FF':'SRI','FG':'Pittsburgh'}[site],scope,'MAE points',unit,
                                     panel['mae'],s['mae'],s['gain'],s['pct'],s['winner'],
                                     {k[2:]:v for k,v in s[interval].items()})


LEVELS = ('95','975','99375')
ISOTOPE_DETAILS = ('donors','competitors','min_omit',*(
    side+k+'_pct' for k in LEVELS for side in ('lower','upper')))


def isotope(row,hidden):
    key = row['comparison']
    select = 'fixed' if int(row['competitors'])==1 else 'reselected'
    main = int(row['draws'])==65536
    groups = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
              'controls':'Controls','disagreement1004':'Controls'}
    kind = groups.get(key.split('/')[0],select)
    if hidden:
        kind = 'Hidden compounds' if key in ('field','kriging','before','older') else 'Hidden controls'
    task = 'Hidden compound' if hidden else 'Citrate'
    study = 1006 if hidden else 1004
    name = 'partners1006' if hidden else 'disagreement1004'
    scope = {'all':'all eligible','shared':'shared six'}[row['roster']] if hidden else 'held donor'
    rec = comparison(study,name,key,kind,not hidden,'donor '+row['method'],main,int(row['draws']),
                     select,task,row['site'],scope,'total variation','donor',
                     *[float(row[k]) for k in ('loss','rival_loss','gain','gain_pct')],row['winner'],
                     {k:[float(row['lower'+k]),float(row['upper'+k])] for k in LEVELS})
    if hidden:
        rec['panel_role'] = 'secondary'
        if main:
            rec['view'] = kind
    for field in ISOTOPE_DETAILS:
        rec[field] = (int if field in ('donors','competitors') else float)(row[field])
    return rec


def division(name,previous):
    scores = source('division_'+name+'_scores.json')
    for site,scopes in scores['panels'].items():
        for scope,panel in scopes.items():
            for key,s in panel['comparisons'].items():
                group = key in ('full','public','singles','local','original','refits') or (
                    key.startswith('history') and key[7:].isdigit())
                selection = 'reselected' if group else 'fixed'
                kind = {'full':'Full field','public':'Public benchmarks','assignment':'Controls',
                        'refits':'Comparable inputs',previous:'Previous field'}.get(key,selection)
                if key.startswith(name+'_'):
                    kind = 'Controls'
                schedule = 'exact recordings' if site.startswith('Clemson') else 'recording bootstrap'
                yield comparison(scores['study'],name+'_joint',key,kind,site!='Clemson10' and scope=='all',
                                 schedule,True,panel['draws'],selection,'Division',site,scope,'Brier',
                                 'recording',panel['nominee'],s['brier'],s['gain'],s['pct'],s['winner'],s['absolute'])


def panels():
    yield from growth()
    for row in source('citrate_disagreement_summary.csv.gz'):
        if float(row['margin'])==0:
            yield isotope(row,False)
    yield from protein()
    for row in source('compound_partners_checks.csv.gz'):
        if float(row['margin'])==0:
            yield isotope(row,True)
    yield from division('maturity','history1001')


def comparisons():
    # Keep one ordered schema for lossless CSV and embedded JSON.
    for row in panels():
        for key in ISOTOPE_DETAILS:
            row.setdefault(key,'')
        yield row


def render(rows):
    # Reuse the validated interactive table. Replace the previous study commentary
    # around the embedded JSON so no method identifiers or source values change.
    head, payload = prior.render(rows).split('const [keys,values]=')
    # Keep the numeric first paragraph and supply the interpretation for this report.
    intro = head.split('</p>')[0].replace('973–981','1003–1007')+'</p>\n'
    table_section = head[head.index('<section>'):]
    public = [r for r in rows if r['view']=='Public benchmarks']
    supported = sum(r['lower_gain']>0 for r in public)
    hidden = [r for r in rows if r['view']=='Hidden compounds' and r['comparison']=='field']
    if len(hidden)!=6 or any(r['gain_percent']>=0 for r in hidden):
        raise ValueError('Hidden compound results changed')
    cava = {r['comparison']:r['gain_percent'] for r in rows if r['panel']=='CAVA'
            and r['schedule_role']=='main'}
    intro += f"""<p>Paired lower limits favored the new models in {supported} of {len(public)}
primary public comparisons. The public sets exclude some strong methods in the full field.
Lower-magnification Clemson recordings are a sensitivity check.</p>
<p><b>Protein ranks at CAVA.</b> The update reduced error by {cava['specialists997']:.3f}% against the previous study's
nominee. It still trailed the strongest alternative by {-cava['full']:.3f}%. Search for CAVA in All comparisons or
<a href="../docs/systems_protein_distillation_results.md">check this comparison</a>.</p>
<p><b>Study 1006, hidden compounds.</b> This secondary task tests the same six compounds across
laboratories as well as each cohort's full set. All six comparisons with the strongest of 60 alternatives
favored the rival on point estimates. Texas and Kidney share a research program.
See <a href="../docs/systems_compound_partners_results.md">the secondary analysis</a>.</p>
"""
    table_section = table_section.replace('<option>Citrate</option>',
                                          '<option>Citrate</option><option>Hidden compound</option>')
    table_section = table_section.replace('Only zero-margin citrate differences appear here.',
        'Citrate and hidden-compound comparisons use a zero margin here. Additional 2% and 5% margins '
        'appear in the <a href="systems_citrate_disagreement_summary.csv.gz">citrate</a> and '
        '<a href="systems_compound_partners_checks.csv.gz">hidden-compound</a> score files.')
    table_section = table_section.replace('interval,\nas in Michigan.', 'interval.')
    table_section = table_section.replace('The three division methods share recordings. ', '')
    table_section = table_section.replace('Both growth studies reuse sites and cell lines.',
                                          'Growth subsets reuse the same sites and cell lines.')
    table_section = table_section.replace('systems_round973','systems_round1003')
    values,script = payload.split(';\nconst reports=')
    script = script.replace('including growth design 974L, which reuses the same sites.',
                            'including the growth subsets and lower-magnification recordings.')
    script = script.replace('Growth only. The matched group','For growth, the matched group')
    script = script.replace('These groups target comparable information access across methods.',
                            'Division compares the two matched refits and their equal mixture.')
    script = script.replace("const notes={", """const notes={
'Hidden compounds':'Study 1006 reconstructs one missing compound profile at a time. Compare 38 earlier alternatives under before, 46 under kriging, 53 under older, and all 60 under field. Every donor draw reselects the leader. The omission minimum uses absolute loss units.',
'Hidden controls':'Study 1006 has 60 fixed alternatives and a reselected group of seven controls. Other schedules include the shorter bootstrap and exact Michigan support for groups.',
""")
    script = script.replace("cell(fmt(r.gain_percent)+'%')",
                            """const extra = r.min_omit==='' ? '' :
      fmt(r['lower'+level+'_pct'])+'% to '+fmt(r['upper'+level+'_pct'])+
      '% · min omission '+fmt(r.min_omit);
    cell(fmt(r.gain_percent)+'%',extra)""")
    script = script.replace("el(id).oninput=()=>{offset=0;show()};","""el(id).oninput=()=>{
  if(id==='study' && !el('task').value){
    if(el('study').value==='1006' && view==='Full field')view='Hidden compounds';
    if(['1003','1004','1005','1007'].includes(el('study').value) && view==='Hidden compounds')view='Full field';
  }
  if(id==='task'){
    if(el('task').value==='Hidden compound'&&view==='Full field')view='Hidden compounds';
    if(el('task').value!=='Hidden compound'&&view==='Hidden compounds')view='Full field';
  }
  offset=0;show();
};""")
    return intro+table_section+'const [keys,values]='+values+';\nconst reports='+script


if __name__=='__main__':
    rows = list(comparisons())
    (ROOT/'systems_round1003.csv').write_text(table(rows))
    (ROOT/'systems_round1003.html').write_text(render(rows))
