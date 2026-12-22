"""Portable paired error comparisons across the historical tests in studies 997–1002."""
import csv
import gzip
import hashlib
import io
import json

from scripts import systems_round973 as prior
from scripts.systems_round973 import ROOT, comparison, table


PINS = {
    'compound_transport_checks.csv.gz': 'f6d606fb1486fe756635ed526f3e50cdb3f2a1b1910ea6005dce4b90c27d81a3',
    'protein_specialists_scores.json.gz': '7b8840fd17e24439b8fe5db0d7da9b97d0c8673d2e6a981b8937dcb93e320b37',
    'growth_copula_scores.json': '49ce2bc92af0be6bf896b51a5efa6164588e8103044f999dd9b8ad037a4a5262',
    'citrate_kriging_summary.csv.gz': '545d219457216e96ad205b934df27716c88cd65ba7dbeee1536ca7cdc5c474c5',
    'citrate_kriging_auxiliary.json': 'd4f21a1c999357d6377f02683a56410ff507ded5a5f871f32e365a704cfacd65',
    'division_analogues_scores.json': 'e92653fc04c173a4f890543c139035885fa0ddc2397a2faaab65cb715022f1fb',
    'division_attention_scores.json': '3d6bf7bb0c13dc0c044702d43e7db3b50bb78c4d44a8f33155c94f0e625d4100',
}


def source(name, root=ROOT):
    raw = (root/('systems_'+name)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError(f'Unexpected score digest for {name}')
    if name.endswith('.gz'):
        raw = gzip.decompress(raw)
    return csv.DictReader(io.StringIO(raw.decode())) if '.csv' in name else json.loads(raw)


def protein():
    scores = source('protein_specialists_scores.json.gz')
    for site,contrasts in scores['sites'].items():
        for key,s in contrasts.items():
            nominee = key.removeprefix('previous/') if key.startswith('previous/') else 'specialists997'
            selection = 'fixed' if s['rivals']==1 else 'reselected'
            kind = {'full':'Full field','public':'Public benchmarks','eligible':'Without own mixtures',
                    'historical':'Historical stress test','previous':'Previous field',
                    'specialists997':'Controls'}.get(key.split('/')[0],selection)
            for draws,ci in s['absolute'].items():
                yield comparison(997,nominee,key,kind,True,'participant bootstrap',
                                 draws=='65536',int(draws),selection,'Protein',site,'five visible',
                                 'rank MSE','participant',s['loss'],s['rival'],s['gain'],s['percent'],
                                 s['winner'],{k.replace('.',''):v for k,v in ci.items()})


def growth():
    name = 'copula'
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


def isotope(row,hidden,study=999):
    key = row['comparison']
    select = 'fixed' if int(row['competitors'])==1 else 'reselected'
    main = int(row['draws'])==65536
    groups = {'expanded':'Full field','previous':'Previous field','field':'Without own mixtures',
              'controls':'Controls','kriging999':'Controls'}
    kind = groups.get(key.split('/')[0],select)
    if hidden:
        kind = 'Hidden compounds' if key in ('field','previous','before','older') else 'Hidden controls'
    task = 'Hidden compound' if hidden else 'Citrate'
    name = 'full' if hidden else 'kriging999'
    scope = 'held donor'
    if study==1002:
        name = 'transport1002'
        scope = {'all':'all eligible','shared':'shared six'}[row['roster']]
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


def citrate():
    for row in source('citrate_kriging_summary.csv.gz'):
        if float(row['margin'])==0:
            yield isotope(row,False)
    aux = source('citrate_kriging_auxiliary.json')
    if aux['study']!=999 or aux['order'][-1]!='full' or len(aux['order'])!=46:
        raise ValueError('Unexpected secondary comparison')
    for records in aux['sites'].values():
        for row in records['intervals']:
            if row['margin']==0:
                yield isotope(row,True)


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
    yield from protein()
    yield from growth()
    yield from citrate()
    yield from division('analogues','history996')
    yield from division('attention','history1000')
    for row in source('compound_transport_checks.csv.gz'):
        if float(row['margin'])==0:
            yield isotope(row,True,1002)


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
    intro = head.split('</p>')[0].replace('973–981','997–1002')+'</p>\n'
    table_section = head[head.index('<section>'):]
    masked = [r for r in rows if r['study']==999 and r['view']=='Hidden compounds']
    def effects(key):
        selected = [r for r in masked if r['comparison']==key]
        sign = 1 if key=='previous' else -1
        if not all(sign*r['gain_percent']>0 for r in selected):
            raise ValueError('Historical comparison direction changed')
        return ', '.join(f"{r['panel']} {abs(r['gain_percent']):.2f}%" for r in selected)
    passed = source('citrate_kriging_auxiliary.json')['decision']['passes']
    outcome = 'passed' if passed else 'did not pass'
    public = [r for r in rows if r['view']=='Public benchmarks']
    supported = sum(r['lower_gain']>0 for r in public)
    intro += f"""<p>The public comparisons had positive lower bounds in {supported} of {len(public)}
primary panels. The lower-magnification Clemson recordings are a sensitivity check.</p>
<p><b>Study 999, hidden compounds.</b> Against the best of 38 earlier estimates,
error fell in all three panels ({effects('previous')}). Only the Texas lung interval excluded zero.
Adding seven new controls raised the benchmark. Error was higher than the best of all 45
alternatives in each panel ({effects('field')}). This secondary endpoint {outcome} its prespecified rule. See
<a href="systems_citrate_kriging_auxiliary.json">the donor checks</a> and select Hidden compounds below.
Texas and Kidney share a research program.</p>
<p><b>Study 1002, same six targets across laboratories.</b> The follow-up also lost to the strongest
alternative in each series. Select Hidden compound to compare the shared six with each original panel.
<a href="../docs/systems_compound_transport_results.md">Read the component checks.</a></p>
<p>The two division methods reuse the same recordings. See
<a href="../docs/systems_round997_results.md">the analysis</a> for the division findings.</p>
"""
    table_section = table_section.replace('<option>Citrate</option>',
                                          '<option>Citrate</option><option>Hidden compound</option>')
    table_section = table_section.replace('Only zero-margin citrate differences appear here.',
                                          'Citrate and hidden-compound comparisons use a zero margin here.')
    table_section = table_section.replace('The three division methods share recordings. ', '')
    table_section = table_section.replace('Both growth studies reuse sites and cell lines.',
                                          'Growth subsets reuse the same sites and cell lines.')
    table_section = table_section.replace('systems_round973','systems_round997')
    values,script = payload.split(';\nconst reports=')
    script = script.replace('including growth design 974L, which reuses the same sites.',
                            'including the growth subsets and lower-magnification recordings.')
    script = script.replace('Growth only. The matched group','For growth, the matched group')
    script = script.replace('These groups target comparable information access across methods.',
                            'Division compares the two matched refits and their equal mixture.')
    script = script.replace("const notes={", """const notes={
'Hidden compounds':'Study 999 hides one non-citrate compound profile at a time. The estimate called full faces 38 alternatives under previous and 45 under field. Study 1002 compares transport1002 with 38 under before, 46 under older and 52 under field for both target sets. Every donor draw reselects the leader. Percent limits and the worst donor omission are shown below the gain.',
'Hidden controls':'Study 999 has 45 fixed rivals. Study 1002 has 52 plus a reselected group of six controls. Other schedules include the shorter bootstrap and exact Michigan support for groups.',
""")
    script = script.replace("cell(fmt(r.gain_percent)+'%')",
                            """const extra = r.min_omit==='' ? '' :
      fmt(r['lower'+level+'_pct'])+'% to '+fmt(r['upper'+level+'_pct'])+
      '% · min omission '+fmt(r.min_omit);
    cell(fmt(r.gain_percent)+'%',extra)""")
    script = script.replace("el(id).oninput=()=>{offset=0;show()};","""el(id).oninput=()=>{
  if(id==='study' && !el('task').value){
    if(el('study').value==='1002' && view==='Full field')view='Hidden compounds';
    if(['997','998','1000','1001'].includes(el('study').value) && view==='Hidden compounds')view='Full field';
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
    (ROOT/'systems_round997.csv').write_text(table(rows))
    (ROOT/'systems_round997.html').write_text(render(rows))
