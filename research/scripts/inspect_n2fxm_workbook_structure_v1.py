"""Read approved OOXML structure; never install a character-data callback."""
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import signal
import sys
import time
import xml.parsers.expat as expat
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SELF='scripts/inspect_n2fxm_workbook_structure_v1.py'
TEST='tests/test_n2fxm_workbook_structure_v1.py'
NOTE='docs/N2FXM_WORKBOOK_STRUCTURE_V1_PLAN.md'
PHASE='n2fxm_workbook_structure_v1'
POLICY='results/resource_budget_phase_v110.json'
PLAN='models/n2fxm_workbook_structure_v1.json'
PEER='results/n2fxm_workbook_structure_prelaunch_review_v1.json'
RESULT='results/n2fxm_workbook_structure_v1.json'
FINDINGS='docs/N2FXM_WORKBOOK_STRUCTURE_V1_RESULT.md'
REVIEW='results/n2fxm_workbook_structure_saved_review_v1.json'
CLOSURE='results/n2fxm_workbook_structure_preservation_v1.json'
FILES=(SELF,TEST,NOTE,PLAN,PEER,RESULT,FINDINGS,REVIEW,CLOSURE)
PARENT_PLAN='models/n2fxm_source_data_intake_v1.json'
PARENT_RESULT='results/n2fxm_source_data_intake_v1.json'
PARENT_REVIEW='results/n2fxm_source_data_intake_saved_review_v1.json'
PARENT_CLOSURE='results/n2fxm_source_data_intake_preservation_v1.json'
HELPER='scripts/capture_n2fxm_source_data_v1.py'
FIXED={POLICY:'956d1804ac47d624c61a9bc4fa1bc1189fa6b03ea14132a178db744d053b6d1d',
 PARENT_PLAN:'d5b1b1b29bc18cf5ec3f5afb4167ea6087a36164c821fd9d44bf42d698424633',
 PARENT_RESULT:'2623a6cc14d5ac9b7d885134b02f0c91f4a443d6674f84fcd207e8a0d615f610',
 PARENT_REVIEW:'08049f8672f967d2a2a290b0b02442ccc95522ec98dce27cd0058a2a627dcccd',
 PARENT_CLOSURE:'194eea93b110116176599ef0e03bcae5c779f1c703cf02a20b49d2794a1f8d6e',
 HELPER:'7789bb1b2f5b134a796f3fabfdddc7bac148d530e431cf7e39216fccdb41e4be'}
INPUTS=(*FIXED,SELF,TEST,NOTE)
CACHE=Path('/home/ubuntu/.cache/vhcell-n2fxm-source-data-intake-v1')
WORKBOOK='source_data.xlsx'
XML_NAMES=('xl/workbook.xml','xl/_rels/workbook.xml.rels',*(f'xl/worksheets/sheet{i}.xml' for i in range(1,7)))
LIMITS={'CPU_seconds':15,'work_wall_seconds':25,'whole_wall_seconds':30,'RSS_bytes':268435456,
 'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
M='http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
P='http://schemas.openxmlformats.org/package/2006/relationships}'
CELL_FIELDS=('address','type','style','formula_present','cached_value_present','inline_string_present')


def require(condition,code):
    if not condition:raise ValueError(code)


def encoded(value):return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_json(payload):
    def unique(pairs):
        result={}
        for key,value in pairs:require(key not in result,'DUPLICATE_JSON_KEY');result[key]=value
        return result
    return json.loads(payload.decode('utf8'),object_pairs_hook=unique,
        parse_constant=lambda _:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def read(path):return parse_json(Path(path).read_bytes())


def failure(error):
    message=str(error);safe=0<len(message)<=100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_' for c in message)
    return {'type':type(error).__name__,'code':message if safe else type(error).__name__,
        'detail_sha256':hashlib.sha256(message.encode('utf8',errors='replace')).hexdigest()}


def xml_structure(payload,start,end):
    require(type(payload) is bytes and 0<len(payload)<=262144 and b'\x00' not in payload,'XML_BYTES')
    parser=expat.ParserCreate(namespace_separator='}')
    def forbidden(*_):raise ValueError('DTD_OR_ENTITY_FORBIDDEN')
    def declaration(version,encoding,standalone):
        require(encoding is None or encoding.lower().replace('-','')=='utf8','XML_ENCODING')
    parser.StartDoctypeDeclHandler=forbidden;parser.EntityDeclHandler=forbidden;parser.ExternalEntityRefHandler=forbidden
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER);parser.XmlDeclHandler=declaration
    # No CharacterDataHandler, DefaultHandler or text-bearing element callback.
    # Expat parses XML syntax, while all character data are discarded internally.
    stack=[];elements=0
    def opened(tag,attrs):
        nonlocal elements
        elements+=1;require(elements<=100000 and len(stack)<64 and len(attrs)<=32,'XML_STRUCTURE_BOUND')
        start(tag,attrs,tuple(stack));stack.append(tag)
    def closed(tag):
        require(stack and stack[-1]==tag,'XML_STACK');end(tag,tuple(stack));stack.pop()
    parser.StartElementHandler=opened;parser.EndElementHandler=closed
    parser.Parse(payload,True);require(not stack,'XML_COMPLETE')


def attribute(attrs,name,cap=128,required=False):
    value=attrs.get(name)
    require((value is not None or not required) and (value is None or len(value.encode('utf8'))<=cap),'ATTRIBUTE_BOUND')
    return value


def workbook_sheets(payload):
    sheets=[];seen_names=set();seen_ids=set();seen_rel=set()
    def start(tag,attrs,parents):
        if not parents:require(tag==M+'workbook','WORKBOOK_ROOT')
        if tag==M+'sheet':
            require(parents==(M+'workbook',M+'sheets'),'SHEET_LOCATION')
            row={'name':attribute(attrs,'name',256,True),'sheet_id':attribute(attrs,'sheetId',64,True),
                'relationship_id':attribute(attrs,R+'id',64,True),'state':attribute(attrs,'state',32)}
            require(row['name'] and row['sheet_id'] and row['relationship_id'] and row['name'] not in seen_names
                and row['sheet_id'] not in seen_ids and row['relationship_id'] not in seen_rel,'DUPLICATE_SHEET')
            seen_names.add(row['name']);seen_ids.add(row['sheet_id']);seen_rel.add(row['relationship_id']);sheets.append(row)
    xml_structure(payload,start,lambda *_:None);require(0<len(sheets)<=6,'SHEET_COUNT')
    return sheets


def workbook_relationships(payload):
    rows=[];seen=set()
    def start(tag,attrs,parents):
        if not parents:require(tag==P+'Relationships','RELATIONSHIP_ROOT')
        if tag==P+'Relationship':
            require(parents==(P+'Relationships',),'RELATIONSHIP_LOCATION')
            row={key:attribute(attrs,key,1024,key!='TargetMode') for key in ('Id','Type','Target','TargetMode')}
            require(row['Id'] and row['Id'] not in seen and row['Type'] and row['Target'],'RELATIONSHIP_IDENTITY')
            seen.add(row['Id']);rows.append(row);require(len(rows)<=128,'RELATIONSHIP_COUNT')
    xml_structure(payload,start,lambda *_:None)
    return rows


def worksheet_structure(payload):
    report={'declared_dimension':None,'stored_rows':0,'stored_cells':0,'formula_cells':0,
        'cells_with_cached_value_element':0,'cells_with_inline_string_element':0,'missing_cell_reference_cells':0,
        'type_counts':None,'style_counts':None,'cell_fields':list(CELL_FIELDS),'prefix_rows':[],'observed_cell_coordinate_bounds':None}
    type_counts=collections.Counter();style_counts=collections.Counter();seen_refs=set();coordinates=[]
    active_row=None;active_cell=None;last_row=0;last_column=0;sheet_data_seen=False;dimension_seen=False
    def start(tag,attrs,parents):
        nonlocal active_row,active_cell,last_row,last_column,sheet_data_seen,dimension_seen
        if not parents:require(tag==M+'worksheet','WORKSHEET_ROOT')
        if tag==M+'dimension':
            require(parents==(M+'worksheet',) and not dimension_seen,'DIMENSION_LOCATION');dimension_seen=True
            report['declared_dimension']=attribute(attrs,'ref',128,True)
        if tag==M+'sheetData':
            require(parents==(M+'worksheet',) and not sheet_data_seen,'SHEET_DATA_LOCATION');sheet_data_seen=True
        if tag==M+'row':
            require(parents==(M+'worksheet',M+'sheetData') and active_row is None,'ROW_LOCATION')
            address=attribute(attrs,'r',16)
            if address is not None:
                require(re.fullmatch('[0-9]+',address) is not None and int(address)>last_row,'ROW_REFERENCE_ORDER');last_row=int(address)
            active_row={'address':address,'stored_cells':0,'cells':[]};last_column=0;report['stored_rows']+=1
        if tag==M+'c':
            require(parents==(M+'worksheet',M+'sheetData',M+'row') and active_cell is None and active_row is not None,'CELL_LOCATION')
            address=attribute(attrs,'r',32);kind=attribute(attrs,'t',32);style=attribute(attrs,'s',32)
            if style is not None:require(re.fullmatch('[0-9]+',style) is not None,'STYLE_ATTRIBUTE')
            if address is not None:
                match=re.fullmatch('([A-Z]+)([0-9]+)',address);require(match is not None,'CELL_REFERENCE')
                column=0
                for letter in match[1]:column=column*26+ord(letter)-64
                row=int(match[2]);require(row>0 and column>last_column and address not in seen_refs,'CELL_REFERENCE_ORDER')
                if active_row['address'] is not None:require(row==int(active_row['address']),'CELL_ROW_MISMATCH')
                last_column=column;seen_refs.add(address);coordinates.append((row,column))
            else:report['missing_cell_reference_cells']+=1
            active_cell={'address':address,'type':kind,'style':style,'formula_present':False,'cached_value_present':False,'inline_string_present':False}
            type_counts[kind]+=1;style_counts[style]+=1;report['stored_cells']+=1;active_row['stored_cells']+=1
        if parents and parents[-1]==M+'c' and tag in (M+'f',M+'v',M+'is'):
            require(active_cell is not None,'CELL_CHILD_LOCATION')
            key={M+'f':'formula_present',M+'v':'cached_value_present',M+'is':'inline_string_present'}[tag]
            require(not active_cell[key],'DUPLICATE_CELL_CHILD');active_cell[key]=True
    def end(tag,stack):
        nonlocal active_cell,active_row
        if tag==M+'c':
            report['formula_cells']+=int(active_cell['formula_present'])
            report['cells_with_cached_value_element']+=int(active_cell['cached_value_present'])
            report['cells_with_inline_string_element']+=int(active_cell['inline_string_present'])
            if report['stored_rows']<=4 and len(active_row['cells'])<12:
                active_row['cells'].append([active_cell[key] for key in CELL_FIELDS])
            active_cell=None
        if tag==M+'row':
            active_row['prefix_cells_omitted']=active_row['stored_cells']>12
            if report['stored_rows']<=4:report['prefix_rows'].append(active_row)
            active_row=None
    xml_structure(payload,start,end);require(sheet_data_seen,'SHEET_DATA_MISSING')
    for key,counter in (('type_counts',type_counts),('style_counts',style_counts)):
        report[key]=[{'value':value,'cells':counter[value]} for value in sorted(counter,key=encoded)]
    if coordinates:
        report['observed_cell_coordinate_bounds']={'minimum_row':min(row for row,_ in coordinates),'maximum_row':max(row for row,_ in coordinates),
            'minimum_column':min(col for _,col in coordinates),'maximum_column':max(col for _,col in coordinates)}
    report.update(prefix_rows_omitted=report['stored_rows']>4,coordinate_bounds_are_nonempty_data_counts=False,
        character_data_callbacks=0,cell_values_accessed=False,formula_text_collected=False)
    return report


def inspect_package(payload,index,expected_sheets=6):
    """Open only the two structural parts and the registered worksheet members."""
    require(type(payload) is bytes and len(payload)<=90200 and type(index) is list,'PACKAGE_BYTES')
    expected={row['name']:row for row in index};require(len(expected)==len(index),'INDEX_DUPLICATE')
    names=('xl/workbook.xml','xl/_rels/workbook.xml.rels',*(f'xl/worksheets/sheet{i}.xml' for i in range(1,expected_sheets+1)))
    require(all(name in expected for name in names) and sum(expected[name]['uncompressed_bytes'] for name in names)<=524288,'SELECTED_XML_AGGREGATE')
    parts={};member_rows=[]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        infos=archive.infolist();require(len(infos)==len(expected) and len({info.filename for info in infos})==len(infos),'CENTRAL_INDEX_COUNT')
        for info in infos:
            row=expected[info.filename]
            require((info.compress_type,info.compress_size,info.file_size,info.CRC)==
                (row['method'],row['compressed_bytes'],row['uncompressed_bytes'],row['CRC32']),'CENTRAL_INDEX_IDENTITY')
        for name in names:
            row=expected[name];require(0<row['uncompressed_bytes']<=262144,'SELECTED_XML_BOUND')
            pieces=[];received=0
            with archive.open(name) as stream:
                while True:
                    block=stream.read(min(65536,row['uncompressed_bytes']+1-received))
                    if not block:break
                    received+=len(block);require(received<=row['uncompressed_bytes'],'SELECTED_XML_LENGTH');pieces.append(block)
            raw=b''.join(pieces)
            require(received==row['uncompressed_bytes'] and hashlib.sha256(raw).hexdigest()==row['uncompressed_sha256'],'SELECTED_XML_HASH')
            parts[name]=raw;member_rows.append({'name':name,'bytes':received,'sha256':row['uncompressed_sha256'],'CRC_and_EOF_verified':True})
    sheets=workbook_sheets(parts[names[0]]);relationships=workbook_relationships(parts[names[1]])
    require(len(sheets)==expected_sheets,'EXPECTED_SHEET_COUNT');by_id={row['Id']:row for row in relationships};resolved=[]
    for sheet in sheets:
        rel=by_id.get(sheet['relationship_id']);require(rel is not None and rel['Type']==R[:-1]+'/worksheet'
            and rel['TargetMode'] in (None,'Internal'),'SHEET_RELATIONSHIP')
        target=rel['Target'];part=target[1:] if target.startswith('/') else 'xl/'+target
        require(part in names[2:] and part not in resolved,'SHEET_TARGET_SCOPE');resolved.append(part)
        sheet.update(part=part,structure=worksheet_structure(parts[part]))
    require(set(resolved)==set(names[2:]),'ALL_WORKSHEETS_MAPPED')
    return {'schema':PHASE+'_core','sheets':sheets,'relationships':relationships,'selected_members':member_rows,
        'selected_expanded_bytes':sum(row['bytes'] for row in member_rows),'character_data_callbacks':0,
        'shared_strings_opened':False,'cell_values_accessed':False,'formula_text_collected':False}


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>24576:
        report={**report,'passed':False,'failure':{'code':'RESULT_CAP'},'structure':None,
            'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
        payload=encoded(report)
    require(len(payload)<=24576,'BOUNDED_FALSE_RESULT');return payload


def contracts():
    return {'schema':PHASE+'_contract','source_cache':str(CACHE),'source_workbook':WORKBOOK,
        'selected_XML_parts':list(XML_NAMES),'maximum_XML_member_bytes':262144,'maximum_selected_XML_bytes':524288,
        'expected_sheets':6,'prefix_stored_rows':4,'prefix_stored_cells_per_row':12,
        'CharacterDataHandler_installed':False,'shared_strings_opened':False,'cell_values_accessed':False,
        'formula_text_collected':False,'numeric_measurement_casts':0,'new_HTTP_calls':0,'new_private_bytes':0,
        'type_and_style_attributes':'Preserve absent as null and explicit values as literal strings.',
        'dimensions':'Declared reference and observed explicit-coordinate bounds separately; neither counts nonempty data.',
        'snapshot_helper':{'path':HELPER,'sha256':FIXED[HELPER],'call':'snapshot(cache); explicit argument, unchanged globals'}}


def profile_contract():
    return {'schema':PHASE,'limits':LIMITS,'contracts':contracts(),'phase_files':list(FILES),
        'maximum_complete_project_bytes':69632,'author_maximum_bytes':32768,'profiles_maximum_bytes':5120,
        'maximum_result_bytes':24576,'findings_maximum_bytes':3072,'review_maximum_bytes':1024,
        'closure_maximum_bytes':3072,'new_private_bytes':0,'result_path':RESULT,'peer_path':PEER}


def verify_map(mapping):
    for name,checksum in mapping.items():
        path=ROOT/name
        require(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.resolve()==path and not path.is_symlink() and path.is_file()
            and type(checksum) is str and len(checksum)==64 and all(c in '0123456789abcdef' for c in checksum)
            and sha(path)==checksum,'PUBLIC_PIN')


def parent_evidence():
    source,review,closure,plan=(read(ROOT/name) for name in (PARENT_RESULT,PARENT_REVIEW,PARENT_CLOSURE,PARENT_PLAN))
    require(source.get('passed') is True and source.get('failure') is None and source.get('MD5_verified') is True
        and source.get('HTTP_calls')==2 and source.get('all_private_files_unchanged_after') is True
        and source.get('all_public_pins_unchanged_after') is True and source.get('inventory_finalized') is True,'SOURCE_INTAKE_ACCEPTED')
    require(review.get('passed') is True and review.get('source_stage_passed') is True
        and review.get('result_sha256')==FIXED[PARENT_RESULT] and review.get('protocol_sha256')==FIXED[PARENT_PLAN]
        and review.get('producer_sha256')==FIXED[HELPER] and review.get('public_private_unchanged') is True,'SOURCE_REVIEW_ACCEPTED')
    require(closure.get('preservation_passed') is True and closure.get('source_stage_passed') is True
        and closure.get('independent_integrity_review_passed') is True and closure.get('private_files_preserved') is True
        and encoded(closure.get('private_journal'))==encoded(source['private_journal'])
        and plan['input_sha256'].get(HELPER)==FIXED[HELPER],'SOURCE_CLOSURE_ACCEPTED')
    for name in (PARENT_PLAN,PARENT_RESULT,PARENT_REVIEW,HELPER):
        descriptor=closure['entries'][name]
        require(descriptor['sha256']==FIXED[name] and descriptor['bytes']==(ROOT/name).stat().st_size,'SELECTED_PUBLIC_LINK')
    index=source['ZIP_index']
    require(index.get('all_members_CRC_and_EOF_verified') is True and index.get('entry_count')==14
        and hashlib.sha256(encoded(index)).hexdigest()==review['ZIP_index_sha256'],'OPAQUE_INDEX_ACCEPTED')
    return source


def authenticate(plan,protocol_sha=None,peer_sha=None):
    require(type(plan) is dict and plan.get('status')=='FROZEN'
        and all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items())
        and type(plan.get('input_sha256')) is dict and set(plan['input_sha256'])==set(INPUTS)
        and all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED.items()),'FROZEN_PLAN')
    verify_map(plan['input_sha256']);source=parent_evidence()
    if protocol_sha is not None:
        verify_map({PLAN:protocol_sha,PEER:peer_sha});peer=read(ROOT/PEER)
        require(peer.get('passed') is True and peer.get('protocol_sha256')==protocol_sha
            and peer.get('producer_sha256')==plan['input_sha256'][SELF],'PEER_BINDING')
    return source


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    def size(names):return sum((ROOT/name).stat().st_size for name in names if (ROOT/name).is_file())
    require(size(FILES)+extra<=69632 and size((SELF,TEST,NOTE))<=32768 and size((PLAN,PEER))<=5120
        and size((RESULT,))+extra<=24576 and size((FINDINGS,))<=3072 and size((REVIEW,))<=1024
        and size((CLOSURE,))<=3072,'PHASE_PARTITIONS')
    remaining=sum(row['remaining_bytes'] for row in policy['open_phases'].values())+policy['reserved_future_output_bytes']
    remaining+=sum(policy['new_private_caches'].values())
    memory=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining']<policy['maximum_project_path_visible_bytes']
        and policy['filesystem_free_lower_bound_after_all_reserves']>=policy['minimum_filesystem_free_bytes']
        and shutil.disk_usage(ROOT).free-remaining-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<15,'RESOURCE_ENVELOPE')


def main(protocol_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+25-time.monotonic()))
    verify_map({PLAN:protocol_sha,PEER:peer_sha});plan=read(ROOT/PLAN);source=authenticate(plan,protocol_sha,peer_sha)
    require(os.getuid()==1000 and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_OWNED_RESULT')
    resources(plan,prelaunch=True)
    # Import only the SHA-authenticated immutable utility, never its main or capture.
    helper=ROOT/HELPER;require(sha(helper)==FIXED[HELPER],'SNAPSHOT_HELPER_PIN')
    source_snapshot=runpy.run_path(str(helper),run_name='__snapshot_only__')['snapshot']
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':protocol_sha,'peer_sha256':peer_sha,
        'input_sha256':plan['input_sha256'],'structure':None,'private_journal':None,
        'all_public_pins_unchanged_after':False,'all_source_files_unchanged_before_after':False,
        'new_HTTP_calls':0,'new_private_bytes':0,'character_data_callbacks':0,'shared_strings_opened':False,
        'cell_values_accessed':False,'formula_text_collected':False,'numeric_measurement_casts':0,
        'rendering_calls':0,'workbook_edits':0,'workbook_exports':0,'calibration_adopted':False}
    try:
        before=source_snapshot(CACHE)
        require(encoded(before)==encoded(source['private_journal']),'ORIGINAL_SOURCE_JOURNAL')
        report['private_journal']=before;payload=(CACHE/WORKBOOK).read_bytes()
        require(len(payload)==before['files'][WORKBOOK]['bytes'] and hashlib.sha256(payload).hexdigest()==before['files'][WORKBOOK]['sha256'],'RAW_WORKBOOK_IDENTITY')
        structure=inspect_package(payload,source['ZIP_index']['entries'])
        report.update(passed=True,structure=structure)
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    signal.setitimer(signal.ITIMER_REAL,max(.001,min(5,started+30-time.monotonic())))
    try:
        authenticate(plan,protocol_sha,peer_sha);report['all_public_pins_unchanged_after']=True
        require(encoded(source_snapshot(CACHE))==encoded(report['private_journal']),'SOURCE_PRESERVATION')
        report['all_source_files_unchanged_before_after']=True;resources(plan)
        require(time.monotonic()-started<30,'WHOLE_WALL')
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    report['elapsed_seconds']=time.monotonic()-started;publication=bounded_result(report)
    try:resources(plan,len(publication))
    except Exception as error:
        report['passed']=False;report['final_publication_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_publication_failure']
        publication=bounded_result(report)
    require(time.monotonic()-started<30,'FINAL_PUBLICATION_WALL')
    descriptor=os.open(ROOT/RESULT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        require(stream.write(publication)==len(publication),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':json.loads(publication)['passed'],'result_sha256':sha(ROOT/RESULT)}))


if __name__=='__main__':main(*sys.argv[1:])
