"""Static inventory of the exact UPR SBML; no rates or trajectories evaluated."""
from datetime import datetime,timezone
import json
import shutil
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import libsbml
from acquire_upr_source_v1 import ROOT,PRIVATE,BLOBS,PHASE_FILES,sha,verify,COMMIT

COMPLETE_FILES=(*PHASE_FILES,'tests/test_upr_model_audit_v1.py','results/upr_static_fixture_failure_v1.json')
OUT='results/upr_source_audit_v1.json'
BUDGET='results/resource_budget_phase_v26.json'
BUDGET_SHA='bc44c6cd9f118e9c3d62c984572e685d3dd9967d32bd9000162f2a156b829eed'

def audit_resources(extra=0):
    if sha(ROOT/BUDGET)!=BUDGET_SHA:raise ValueError('Resource receipt changed')
    budget=json.loads((ROOT/BUDGET).read_text());paths=[PRIVATE,*PRIVATE.rglob('*')]
    if any(p.is_symlink() or p.stat().st_uid!=1000 or p.stat().st_mode&0o777!=(0o700 if p.is_dir() else 0o600) for p in paths):raise ValueError('Private ownership/mode')
    logical=sum(p.stat().st_size for p in paths);allocated=sum(p.stat().st_blocks*512 for p in paths)
    own=sum((ROOT/n).stat().st_size for n in COMPLETE_FILES if (ROOT/n).is_file())+extra
    future=budget['reserved_future_output_bytes']+budget['remaining_phase_bytes']-budget['open_phases']['upr_static_audit_v1']['remaining_bytes']+max(0,36864-own)+budget['this_resource_metadata_reserved_bytes']
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+extra;free=shutil.disk_usage(ROOT).free-extra
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    if max(logical,allocated)>262144 or own>36864 or project+future>=1073741824 or free-future-max(0,262144-max(logical,allocated))<=1073741824 or memory<6442450944:raise ValueError('Complete phase/cache/project/free/memory guard')
    return dict(phase_bytes=own,private_logical_bytes=logical,private_allocated_bytes=allocated,project_bytes=project,root_free_bytes=free,MemAvailable_bytes=memory)



def reaction_row(reaction):
    sides=lambda refs:[[x.getSpecies(),x.getStoichiometry()] for x in refs]
    return {'id':reaction.getId(),'reactants':sides(reaction.getListOfReactants()),
        'products':sides(reaction.getListOfProducts()),'math':libsbml.formulaToL3String(reaction.getKineticLaw().getMath())}


def owners(model,species):
    return [reaction_row(r) for r in model.getListOfReactions() if
        sum(x.getStoichiometry() for x in r.getListOfProducts() if x.getSpecies()==species)>
        sum(x.getStoichiometry() for x in r.getListOfReactants() if x.getSpecies()==species)]


def main():
    output=ROOT/OUT
    if output.exists():raise ValueError('Preserve existing audit')
    report={'schema':'upr_static_audit_v1','passed':False,'failure':None,'created_UTC':datetime.now(timezone.utc).isoformat()}
    try:
        audit_resources();acquisition=json.loads((ROOT/'results/upr_source_acquisition_v1.json').read_text())
        if acquisition['passed'] is not True:raise ValueError('Successful authenticated acquisition required')
        for name,(size,blob) in BLOBS.items():
            path=PRIVATE/Path(name).name;verify(path.read_bytes(),size,blob)
            prior=next(e for e in acquisition['entries'] if e['source_path']==name)
            if sha(path)!=prior['sha256']:raise ValueError('Acquisition continuity changed')
        if sha(PRIVATE/'manifest.json')!=acquisition['private_manifest_sha256']:raise ValueError('Private manifest changed')
        xml=PRIVATE/'BIOMD0000000446.xml';document=libsbml.readSBMLFromFile(str(xml));model=document.getModel()
        if model is None or document.getNumErrors():raise ValueError('Unexpected SBML parse errors')
        species=list(model.getListOfSpecies());reactions=list(model.getListOfReactions());parameters=list(model.getListOfParameters())
        report.update(source_commit=COMMIT,source_XML_sha256=sha(xml),acquisition_sha256=sha(ROOT/'results/upr_source_acquisition_v1.json'),
            model_id=model.getId(),SBML=[document.getLevel(),document.getVersion()],
            counts={'species':len(species),'reactions':len(reactions),'parameters':len(parameters),
                'constant_parameters':sum(p.getConstant() for p in parameters),'assignment_rules':model.getNumRules(),
                'events':model.getNumEvents(),'initial_assignments':model.getNumInitialAssignments(),'functions':model.getNumFunctionDefinitions()},
            compartments=[[c.getId(),c.getSize(),c.getUnits(),c.getConstant()] for c in model.getListOfCompartments()],
            species_by_compartment={c.getId():[s.getId() for s in species if s.getCompartment()==c.getId()] for c in model.getListOfCompartments()},
            all_species_initial_amounts_zero=all(s.isSetInitialAmount() and s.getInitialAmount()==0 for s in species),
            all_species_hasOnlySubstanceUnits=all(s.getHasOnlySubstanceUnits() for s in species),
            species_substance_units=sorted(set(s.getSubstanceUnits() for s in species)),
            constant_parameters={p.getId():p.getValue() for p in parameters if p.getConstant()},
            parameter_units={u:[p.getId() for p in parameters if p.getUnits()==u] for u in sorted(set(p.getUnits() for p in parameters))},
            assignment_target_stored_values={p.getId():p.getValue() for p in parameters if not p.getConstant()},
            rules={r.getVariable():libsbml.formulaToL3String(r.getMath()) for r in model.getListOfRules()},
            functions={f.getId():libsbml.formulaToL3String(f.getMath()) for f in model.getListOfFunctionDefinitions()},
            units={u.getId():[[libsbml.UnitKind_toString(x.getKind()),x.getExponent(),x.getScale(),x.getMultiplier()] for x in u.getListOfUnits()] for u in model.getListOfUnitDefinitions()},
            all_reactions_irreversible=all(not r.getReversible() for r in reactions),
            local_parameter_count=sum(r.getKineticLaw().getNumParameters() for r in reactions))
        selected=['UFPT','mXbp1u','mXbp1s','Xbp1s','BiPT','ATF6p50','ATF4','mCHOP','CHOP','mGADD34','GADD34']
        report['positive_net_owners']={name:owners(model,name) for name in selected}
        report['correction_laws']={name:libsbml.formulaToL3String(model.getReaction(name).getKineticLaw().getMath()) for name in ['reu7','reu8']}
        document.checkConsistency();report['consistency']={'error_count':sum(document.getError(i).getSeverity()>=libsbml.LIBSBML_SEV_ERROR for i in range(document.getNumErrors())),
            'messages':[[document.getError(i).getErrorId(),document.getError(i).getSeverityAsString()] for i in range(document.getNumErrors())],
            'warning_scope':'99505: literal-number units prevent complete verification.'}
        assert report['counts']=={'species':27,'reactions':62,'parameters':94,'constant_parameters':83,'assignment_rules':11,'events':0,'initial_assignments':0,'functions':3}
        assert all('tmr' in f for f in report['correction_laws'].values())
        assert report['rules']['mUFPT']=='13' and model.getParameter('extATT').getValue()==0 and model.getParameter('kbu').getValue()==0
        notice=(PRIVATE/'LICENSE.txt').read_text();readme=(PRIVATE/'README.md').read_text()
        assert 'CC0 1.0 Universal' in notice and 'public domain' in readme and '20140916' in readme
        report['license']={'notice':'CC0 1.0 Universal',
            'notice_sha256':sha(PRIVATE/'LICENSE.txt'),'README_sha256':sha(PRIVATE/'README.md')}
        report.update(passed=True,producer_sha256=sha(__file__),tests_sha256=sha(ROOT/'tests/test_upr_model_audit_v1.py'),
            installed_libSBML=libsbml.getLibSBMLDottedVersion(),resource_sha256=BUDGET_SHA,model_RHS_or_rate_or_solver_calls=0)
    except Exception as error:report['failure']={'type':type(error).__name__,'message':str(error)}
    body=(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n').encode()
    current=sum((ROOT/n).stat().st_size for n in COMPLETE_FILES if (ROOT/n).is_file())
    audit_resources(len(body))
    if current+len(body)+1800>36864:raise ValueError(f'Complete phase {current}+audit{len(body)}+closure1800 >36864')
    with output.open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':report['passed'],'failure':report['failure'],'audit_sha256':sha(output),'audit_bytes':len(body),'phase_before_doc_closure':current+len(body)}))
    return int(not report['passed'])


if __name__=='__main__':raise SystemExit(main())
