"""Extract only authorized cached RBC source members; no network or model run."""
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE='/run/user/1000/vhcell-rbc-source-xuruoe30/publisher_source.tar.gz'
ARCHIVE_SHA256='8ff74398a5907282327aa40bbfac1c342bad1a55e94d7dba93212a322198c2f8'
INVENTORY='results/rbc_2017_archive_inventory_v1.json'
INVENTORY_SHA256='a34701731a484f0e0a5ed4491cf4f1ab7862eb99cd3f4bbbf6510b06e69dbde2'
SELECTED={'S1 model files/modelw10enzyme_modules.xml':418907,
    'S1 model files/massmodel.xml':219697,'S1 model files/model information.txt':450,
    'S1 model files/mathematical_models/modelw10enzyme_modules.m':388708,
    'S1 model files/mathematical_models/massmodel.m':121909}


def sha(raw):return hashlib.sha256(raw).hexdigest()


def extract_selected(raw,expected_sha256,selected,destination,*,maximum_expanded=16*1024**2,reuse_existing=False):
    if sha(raw)!=expected_sha256:raise ValueError('Cached archive SHA256 mismatch')
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as source:
        expanded=source.read(maximum_expanded+1)
    if len(expanded)>maximum_expanded:raise ValueError('Expanded archive limit exceeded')
    if len({Path(name).name for name in selected})!=len(selected):raise ValueError('Selected basename collision')
    retained=[]
    with tarfile.open(fileobj=io.BytesIO(expanded),mode='r:') as archive:
        members=archive.getmembers()
        for name,size in selected.items():
            candidates=[member for member in members if member.name==name]
            if len(candidates)!=1 or not candidates[0].isfile() or candidates[0].size!=size:
                raise ValueError('Exact unique regular source member/length required: '+name)
            content=archive.extractfile(candidates[0]).read(size+1)
            if len(content)!=size:raise ValueError('Selected member length mismatch')
            retained.append((name,content))
    if not reuse_existing:destination.mkdir(mode=0o700)
    elif not destination.is_dir() or destination.is_symlink():raise ValueError('Existing private source directory required')
    checked=[]
    for name,content in retained:
        path=destination/Path(name).name
        if reuse_existing:
            if path.is_symlink() or path.read_bytes()!=content or path.stat().st_mode & 0o777 != 0o600:
                raise ValueError('Existing private source identity or permission changed')
        else:
            descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(descriptor,'wb') as stream:stream.write(content)
        checked.append({'archive_member':name,'private_path':str(path),'bytes':len(content),'sha256':sha(content)})
    return checked


def sbml_inventory(path):
    root=ET.fromstring(path.read_bytes());ns={'s':root.tag.split('}')[0][1:]};model=root.find('s:model',ns)
    def listed(kind,tag):return model.findall('s:listOf'+kind+'/s:'+tag,ns)
    species=listed('Species','species');reactions=listed('Reactions','reaction')
    return {'SBML':root.attrib,'model_id':model.get('id'),'compartments':[item.attrib for item in listed('Compartments','compartment')],
        'unit_definitions':[ET.tostring(item,encoding='unicode') for item in listed('UnitDefinitions','unitDefinition')],
        'species_count':len(species),'reaction_count':len(reactions),'parameter_count':len(listed('Parameters','parameter')),
        'boundary_species_ids':[item.get('id') for item in species if item.get('boundaryCondition')=='true'],
        'rules_count':len(model.findall('s:listOfRules/*',ns)),
        'events_count':len(listed('Events','event')),'initial_assignments_count':len(listed('InitialAssignments','initialAssignment')),
        'function_definitions_count':len(listed('FunctionDefinitions','functionDefinition')),
        'free_currency_species':[item.attrib for item in species if len(item.get('id',''))<28 and any(token in (item.get('id','')+' '+item.get('name','')).lower()
            for token in ['atp','adp','amp','nadp','nadh','nad_','gsh','gssg','phosphate'])]}


def main():
    receipt=(ROOT/INVENTORY).read_bytes()
    if sha(receipt)!=INVENTORY_SHA256:raise ValueError('Pinned archive inventory required')
    raw=Path(ARCHIVE).read_bytes()
    if len(raw)!=139849:raise ValueError('Exact cached archive length required')
    prefix=Path(ARCHIVE).parent/'audited_sources_v1'
    members=extract_selected(raw,ARCHIVE_SHA256,SELECTED,prefix,reuse_existing=prefix.exists())
    checked={'created_utc':datetime.now(timezone.utc).isoformat(),'archive_sha256':ARCHIVE_SHA256,
        'inventory_sha256':INVENTORY_SHA256,'selected_members':members,
        'source_code_sha256':sha(Path(__file__).read_bytes()),
        'prior_formatter_failure':{'source_sha256':'6d453f674c16962b20a2410809cac6e561b8990a6de8e3bea77bd27adf6467aa','reason':'Verbose static inventory exceeded own32KiB receipt cap; selected private files extracted correctly, no durable receipt or model execution. Reuse authenticates all selected bytes and0600 permissions without rewriting.'},
        'model_information':(prefix/'model information.txt').read_text(),
        'SBML_inventory':{name:sbml_inventory(prefix/name) for name in ['modelw10enzyme_modules.xml','massmodel.xml']},
        'archive_unchanged_after':sha(Path(ARCHIVE).read_bytes())==ARCHIVE_SHA256,
        'source_only':True,'network_calls':0,'ODE_or_RoadRunner_calls':0,'durable_model_copy':False}
    encoded=(json.dumps(checked,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>32768:raise ValueError('Compact source receipt limit exceeded')
    path=ROOT/'results/rbc_2017_source_inventory_v1.json'
    with path.open('xb') as stream:stream.write(encoded)
    print(json.dumps({'receipt':str(path.relative_to(ROOT)),'sha256':sha(encoded),'bytes':len(encoded),
        'private_source_bytes':sum(item['bytes'] for item in members),'model_runs':0}))


if __name__=='__main__':main()
