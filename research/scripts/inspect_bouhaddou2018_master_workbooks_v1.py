"""Bounded read-only original master/Names workbook intake; no recalculation."""
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import runpy
import stat
import struct
import time
import xml.parsers.expat
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
PHASE='bouhaddou2018_master_workbooks_v1'
SELF='scripts/inspect_bouhaddou2018_master_workbooks_v1.py'
TEST='tests/test_bouhaddou2018_master_workbooks_v1.py'
NOTE='docs/BOUHADDOU2018_MASTER_WORKBOOKS_V1_PLAN.md'
AUTHOR_FILES=(SELF,TEST,NOTE)
AUDITOR='code_history/review_bouhaddou2018_master_workbooks_v1.py'
AUDITOR_TEST='tests/test_bouhaddou2018_master_workbooks_review_v1.py'
SAVED_REVIEW='results/bouhaddou2018_master_workbooks_independent_v1.json'
ROOT_PRODUCER='code_history/review_bouhaddou2018_master_workbooks_root_v1.py'
DRAFT='models/bouhaddou2018_master_workbooks_draft_v1.json'
FINAL='models/bouhaddou2018_master_workbooks_v1.json'
PEER_REVIEW='results/bouhaddou2018_master_workbooks_prelaunch_v1.json'
ROOT_REVIEW='results/bouhaddou2018_master_workbooks_root_v1.json'
RESULT='results/bouhaddou2018_master_workbooks_v1.json'
FINDINGS='docs/BOUHADDOU2018_MASTER_WORKBOOKS_V1_FINDINGS.md'
CLOSURE='results/bouhaddou2018_master_workbooks_preservation_v1.json'
LOG='runs/bouhaddou2018_master_workbooks_v1.log'
EXIT='runs/bouhaddou2018_master_workbooks_v1_exit.json'
OUTPUT_DIR='runs/bouhaddou2018_master_workbooks_v1'
BOOKS=('master_MCF10A.xlsx','Names.xlsx')
RAW_FILES=tuple(OUTPUT_DIR+'/'+name for name in BOOKS)
PHASE_FILES=(*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,SAVED_REVIEW,ROOT_PRODUCER,DRAFT,FINAL,
    PEER_REVIEW,ROOT_REVIEW,*RAW_FILES,RESULT,FINDINGS,CLOSURE,LOG,EXIT)
POLICY='results/resource_budget_phase_v130.json'
POLICY_SHA='5cfb2fd9344ce336d1dffeb1b3848a2348fc454779a5416ae1d25f9fd7e88736'
INDEX='results/bouhaddou2018_construction_archive_index_v1.json'
INDEX_SHA='97a10335ea1dfe8470bf28d00ba25852befe03ec6afbe894acdb5c7cbf4e88cf'
CAPTURE_HELPER='scripts/capture_bouhaddou2018_construction_code_v1.py'
CAPTURE_SHA='884710c98d0a36a6ba40f175a8f9ba1908c1cd48a6d38f346a19636edee1cb13'
MANUAL_HELPER='code_history/review_bouhaddou2018_construction_code_v1.py'
MANUAL_SHA='8a680b0b068986a499f61334e4cce0248c29339a3f5b75b1a4fdf887a6cf326d'
BASE='code_Pub_Nov2017_FINAL_Revised/'
SELECTED={BASE+BOOKS[0]:73769,BASE+BOOKS[1]:62160}
REQUIREMENTS={BASE+BOOKS[0]:{'uncompressed_bytes':73769,'compressed_bytes':64687,'CRC32':'17e5637b','method':8},
    BASE+BOOKS[1]:{'uncompressed_bytes':62160,'compressed_bytes':48849,'CRC32':'eba8af36','method':8}}
ARCHIVE_BYTES=2605104
ARCHIVE_SHA='bb949cd693f744e6472e84143ff7e141a6b0f6e66d897fe40fcfe9ac43621524'
FIXED_PINS={POLICY:POLICY_SHA,INDEX:INDEX_SHA,CAPTURE_HELPER:CAPTURE_SHA,MANUAL_HELPER:MANUAL_SHA}
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,ROOT_PRODUCER)
LIMITS={'CPU_seconds':30,'acquisition_seconds':15,'work_wall_seconds':35,'whole_wall_seconds':45,
    'RSS_bytes':268435456,'CPU_affinity':[0],'core_limit':0,'prelaunch_MemAvailable_bytes':7516192768,
    'live_MemAvailable_bytes':6442450944}
PARTITION={'author':69632,'independent_including_receipt':65536,'root':24576,'profiles':24576,
    'two_literal_workbooks':147456,'complete_projection':393216,'findings':16384,'closure':8192,
    'log_exit':8192,'unassigned':28672}
XML_BOUNDS={'maximum_members':128,'maximum_member_bytes':2097152,'maximum_expanded_bytes_per_workbook':8388608,
    'maximum_XML_nodes_per_part':100000,'maximum_rows_per_sheet':4096,'maximum_cells_per_book':16384,
    'maximum_character_bytes_per_book':1048576,'maximum_character_bytes_per_node':16384}
SHEET_NS=('http://schemas.openxmlformats.org/spreadsheetml/2006/main',
    'http://purl.oclc.org/ooxml/spreadsheetml/main')
REL_NS=('http://schemas.openxmlformats.org/package/2006/relationships',
    'http://purl.oclc.org/ooxml/package/relationships')
STRING_TYPES=('s','str','inlineStr')
CELL_FIELDS=['attributes','v_count','f_count','is_count','v_text','f_nodes','inline_tree','string_value']


def need(condition,message):
    if not condition:raise ValueError(message)


def encoded(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def sha(body):return hashlib.sha256(body).hexdigest()


def streamed_json(value,limit=0):
    """Count/hash the COMPLETE canonical object, retaining at most limit bytes."""
    digest=hashlib.sha256();size=0;kept=bytearray()
    encoder=json.JSONEncoder(sort_keys=True,separators=(',',':'),allow_nan=False)
    def consume(body):
        nonlocal size
        size+=len(body);digest.update(body)
        if size<=limit:kept.extend(body)
        else:kept.clear()
    for token in encoder.iterencode(value):consume(token.encode())
    consume(b'\n')
    return {'bytes':size,'sha256':digest.hexdigest(),'body':bytes(kept) if size<=limit else None}


def strict_json(body):
    def pairs(rows):
        result={}
        for key,value in rows:need(key not in result,'DUPLICATE_JSON_KEY');result[key]=value
        return result
    def invalid(_):raise ValueError('NONFINITE_JSON')
    return json.loads(body,object_pairs_hook=pairs,parse_constant=invalid)


def local(tag):return tag.split('}',1)[-1]


def prefix(tag):return tag[:tag.index('}')+1] if '}' in tag else ''


def xml_tree(payload,text_policy=None,character_observer=None):
    """No character callback exists except while an explicitly selected node is open."""
    parser=xml.parsers.expat.ParserCreate(namespace_separator='}');stack=[];root=[];nodes=0;total=0
    def expanded(name):return '{'+name if '}' in name else name
    def forbidden(*_):raise ValueError('XML_DTD_OR_ENTITY_FORBIDDEN')
    def characters(value):
        nonlocal total
        node=stack[-1];size=len(value.encode());total+=size
        need(total<=XML_BOUNDS['maximum_character_bytes_per_book']
            and len(node[2].encode())+size<=XML_BOUNDS['maximum_character_bytes_per_node'],'XML_CHARACTER_CAP')
        if character_observer is not None:character_observer(value)
        node[2]+=value
    def select_handler():
        parser.CharacterDataHandler=characters if stack and stack[-1][2] is not None else None
    def start(tag,attributes):
        nonlocal nodes
        nodes+=1;need(nodes<=XML_BOUNDS['maximum_XML_nodes_per_part'] and len(stack)<64,'XML_NODE_DEPTH_CAP')
        node=[expanded(tag),{expanded(k):v for k,v in attributes.items()},None,[]]
        if text_policy is not None and text_policy(node,stack):node[2]=''
        if stack:stack[-1][3].append(node)
        else:root.append(node)
        stack.append(node);select_handler()
    def end(_):stack.pop();select_handler()
    parser.StartElementHandler=start;parser.EndElementHandler=end
    parser.StartDoctypeDeclHandler=forbidden;parser.EntityDeclHandler=forbidden;parser.ExternalEntityRefHandler=forbidden
    parser.Parse(payload,True);need(len(root)==1 and not stack,'ONE_XML_ROOT');return root[0]


def children(node,name):return [child for child in node[3] if child[0]==prefix(node[0])+name]


def one(node,name):
    found=children(node,name);need(len(found)<=1,'DUPLICATE_XML_ELEMENT:'+name)
    return found[0] if found else None


def without_text(node):
    return [node[0],dict(node[1]),None,[without_text(child) for child in node[3]]]


def opaque_package(payload):
    need(type(payload) is bytes and 0<len(payload)<=147456,'WORKBOOK_BYTES')
    cursor=len(payload)
    while True:
        position=payload.rfind(b'PK\x05\x06',max(0,len(payload)-65557),cursor)
        need(position>=0,'WORKBOOK_EXACT_ZIP_END')
        if position+22<=len(payload):
            end=struct.unpack_from('<4s4H2IH',payload,position)
            if position+22+end[-1]==len(payload):break
        cursor=position
    need(end[1]==end[2]==0 and end[3]==end[4] and end[5]+end[6]==position,'WORKBOOK_ZIP_EOF')
    parts={};index=[];expanded=0
    # A comment can contain a false end signature that confuses stdlib's search.
    # Only this equivalent RAM envelope loses the opaque comment; original bytes
    # remain unchanged, hashed and retained, and every member byte is untouched.
    reader_payload=payload[:position+20]+b'\0\0'
    with zipfile.ZipFile(io.BytesIO(reader_payload)) as archive:
        rows=archive.infolist();need(0<len(rows)<=128 and len(rows)==end[4] and not archive.comment,'WORKBOOK_ZIP_DIRECTORY')
        for entry in rows:
            name=entry.filename;path=PurePosixPath(name)
            need(type(name) is str and bool(name) and not path.is_absolute() and '..' not in path.parts
                and '\\' not in name and name not in parts and len(name.encode())<=512,'SAFE_UNIQUE_PART_NAME')
            need(entry.compress_type in (0,8) and not entry.flag_bits&~0x80e
                and stat.S_IFMT(entry.external_attr>>16)!=stat.S_IFLNK,'OPAQUE_PART_FORMAT')
            expanded+=entry.file_size
            need(0<=entry.file_size<=2097152 and expanded<=8388608,'OPAQUE_PART_EXPANSION_CAP')
            # ZipFile can ignore bytes after a compressed stream's EOF. Verify
            # the entire declared local compressed slice before any XML parse.
            offset=entry.header_offset
            need(0<=offset and offset+30<=end[6],'OPAQUE_COMPRESSED_BOUNDARY')
            header=struct.unpack_from('<4s5H3I2H',payload,offset)
            start=offset+30+header[9]+header[10];stop=start+entry.compress_size
            need(header[0]==b'PK\x03\x04' and header[2]==entry.flag_bits and header[3]==entry.compress_type
                and start<=stop<=end[6],'OPAQUE_COMPRESSED_BOUNDARY')
            compressed=payload[start:stop]
            if entry.compress_type==0:
                decoded=compressed;need(len(decoded)==entry.file_size,'OPAQUE_COMPRESSED_BOUNDARY')
            else:
                inflater=zlib.decompressobj(-15);decoded=inflater.decompress(compressed,entry.file_size+1)
                need(len(decoded)==entry.file_size and inflater.eof and not inflater.unused_data
                    and not inflater.unconsumed_tail,'OPAQUE_COMPRESSED_BOUNDARY')
            with archive.open(entry) as stream:
                body=stream.read(entry.file_size+1);need(len(body)==entry.file_size and not stream.read(1),'OPAQUE_PART_CRC_EOF')
            need(body==decoded,'OPAQUE_COMPRESSED_BOUNDARY')
            need(not entry.is_dir() or body==b'','NONEMPTY_DIRECTORY_PART')
            parts[name]=body;index.append({'path':name,'method':entry.compress_type,'compressed_bytes':entry.compress_size,
                'uncompressed_bytes':entry.file_size,'CRC32':format(entry.CRC,'08x'),'sha256':sha(body)})
    return parts,index


def relationship_part(attributes):
    target=attributes.get('Target');need(type(target) is str and target and '\\' not in target and '?' not in target
        and '#' not in target,'INTERNAL_RELATIONSHIP_TARGET')
    need(attributes.get('TargetMode','Internal')=='Internal' and '://' not in target,'EXTERNAL_PART_FORBIDDEN')
    result=posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join('xl',target))
    need(result not in ('.','..') and not result.startswith('../'),'RELATIONSHIP_PACKAGE_ESCAPE');return result


def metadata_sheet(tree):
    need(local(tree[0])=='worksheet' and tree[0].split('}',1)[0][1:] in SHEET_NS,'WORKSHEET_NAMESPACE')
    dimension=one(tree,'dimension');format_node=one(tree,'sheetFormatPr');data=one(tree,'sheetData')
    columns=[dict(col[1]) for group in children(tree,'cols') for col in children(group,'col')]
    merges=[dict(item[1]) for group in children(tree,'mergeCells') for item in children(group,'mergeCell')]
    rows=[];seen_rows=set();seen_cells=set();last_row=0;cell_count=0;types=Counter();styles=Counter();counts=Counter()
    for row in data[3] if data is not None else []:
        need(row[0]==prefix(tree[0])+'row','UNSUPPORTED_ROW_CHILD');number=None
        if 'r' in row[1]:
            token=row[1]['r'];need(re.fullmatch('[0-9]+',token) is not None,'ROW_REFERENCE')
            number=int(token);need(last_row<number<=1048576 and number not in seen_rows,'ROW_ORDER_OR_DUPLICATE')
            seen_rows.add(number);last_row=number
        cells=[];last_column=0;cell_row=number
        for cell in row[3]:
            need(cell[0]==prefix(tree[0])+'c' and all(item[0] in
                {prefix(tree[0])+name for name in ('v','f','is')} for item in cell[3]),'UNSUPPORTED_CELL_CHILD')
            attributes=dict(cell[1]);coordinate=attributes.get('r')
            if coordinate is not None:
                match=re.fullmatch('([A-Z]{1,3})([0-9]+)',coordinate);need(match is not None,'CELL_REFERENCE')
                column=0
                for letter in match[1]:column=column*26+ord(letter)-64
                row_number=int(match[2]);need(0<row_number<=1048576 and last_column<column<=16384,'CELL_ORDER_OR_RANGE')
                if cell_row is None:cell_row=row_number
                need(row_number==cell_row and (column,row_number) not in seen_cells,'CELL_ROW_OR_DUPLICATE')
                seen_cells.add((column,row_number));last_column=column
            values,formulas,inline=(children(cell,name) for name in ('v','f','is'))
            need(all(len(items)<=1 for items in (values,formulas,inline)),'DUPLICATE_CELL_CONTENT')
            kind=attributes.get('t');types[kind]+=1;styles[attributes.get('s')]+=1
            counts['cells']+=1;counts['v_cells']+=bool(values);counts['formula_cells']+=bool(formulas)
            counts['inline_cells']+=bool(inline);counts['string_cells']+=kind in STRING_TYPES
            counts['formula_string_cells']+=bool(formulas) and kind in STRING_TYPES
            cells.append([attributes,len(values),len(formulas),len(inline),None,
                [[dict(node[1]),None] for node in formulas],without_text(inline[0]) if inline else None,None])
        rows.append([dict(row[1]),cells]);cell_count+=len(cells)
    need(len(rows)<=4096 and cell_count<=16384,'WORKSHEET_ROW_CELL_CAP')
    counts['rows']=len(rows)
    result={key:int(counts[key]) for key in ('rows','cells','formula_cells','v_cells','inline_cells','string_cells','formula_string_cells')}
    result['types']=[[key,types[key]] for key in sorted(types,key=encoded)]
    result['styles']=[[key,styles[key]] for key in sorted(styles,key=encoded)]
    return {'dimension':dict(dimension[1]) if dimension else None,'columns':columns,'merges':merges,
        'sheet_format':dict(format_node[1]) if format_node else None,'rows':rows,'counts':result}


def prepare_book(name,payload,parts,index):
    kind='master' if name==BOOKS[0] else 'names'
    need('xl/workbook.xml' in parts and 'xl/_rels/workbook.xml.rels' in parts,'WORKBOOK_REQUIRED_PARTS')
    workbook=xml_tree(parts['xl/workbook.xml']);rels=xml_tree(parts['xl/_rels/workbook.xml.rels'])
    need(local(workbook[0])=='workbook' and workbook[0].split('}',1)[0][1:] in SHEET_NS
        and local(rels[0])=='Relationships' and rels[0].split('}',1)[0][1:] in REL_NS,'WORKBOOK_NAMESPACE')
    relationship_map={};styles_part=sst_part=None;related_types=set()
    for node in rels[3]:
        need(local(node[0])=='Relationship' and node[1].get('Id') not in relationship_map,'RELATIONSHIP_ID')
        attributes=dict(node[1]);relationship_map[attributes.get('Id')]=attributes
        suffix=attributes.get('Type','').rsplit('/',1)[-1]
        if suffix in ('styles','sharedStrings'):
            need(suffix not in related_types,'DUPLICATE_STYLES_OR_SST_REL');related_types.add(suffix)
            if suffix=='sharedStrings' and attributes.get('TargetMode','Internal')=='External':continue
            part=relationship_part(attributes);need(part in parts,'RELATED_PART_MISSING')
            if suffix=='styles':need(styles_part is None,'DUPLICATE_STYLES_REL');styles_part=part
            else:need(sst_part is None,'DUPLICATE_SST_REL');sst_part=part
    sheet_root=one(workbook,'sheets');need(sheet_root is not None and len(sheet_root[3])<=32,'SHEET_REGISTRY')
    sheets=[];names=set();ids=set();contexts=[]
    for node in sheet_root[3]:
        attributes=dict(node[1]);sheet_name=attributes.get('name');identifier=attributes.get('sheetId')
        relation_ids=[value for key,value in attributes.items() if key.endswith('}id')]
        need(local(node[0])=='sheet' and type(sheet_name) is str and sheet_name and sheet_name not in names
            and identifier not in ids and len(relation_ids)==1 and relation_ids[0] in relationship_map,'UNIQUE_SHEET_IDENTITY')
        names.add(sheet_name);ids.add(identifier);relationship=relationship_map[relation_ids[0]]
        selected=kind=='names' or sheet_name in ('gene','cellparams','tlparams')
        part=relationship_part(relationship) if selected or relationship.get('TargetMode','Internal')=='Internal' else None
        sheet={'name':sheet_name,'attributes':attributes,'relationship':relationship,'part':part,'selected':selected,
            **{key:None for key in ('dimension','columns','merges','sheet_format','rows','counts')}}
        if selected:
            need(part in parts and relationship.get('Type','').endswith('/worksheet'),'SELECTED_WORKSHEET_PART')
            tree=xml_tree(parts[part]);need(tree[0]==prefix(workbook[0])+'worksheet','CONSISTENT_WORKSHEET_NAMESPACE')
            metadata=metadata_sheet(tree);sheet.update(metadata);contexts.append((sheet,metadata))
        sheets.append(sheet)
    if kind=='master':need({'gene','cellparams','tlparams'}<=names,'ALL_THREE_MASTER_SHEETS')
    need(sum(item['counts']['cells'] for item,_ in contexts)<=16384,'BOOK_CELL_CAP')
    calculation=one(workbook,'calcPr');styles=xml_tree(parts[styles_part]) if styles_part else None
    if styles is not None:need(local(styles[0])=='styleSheet','STYLES_ROOT')
    book={'name':name,'kind':kind,'bytes':len(payload),'sha256':sha(payload),'package_index':index,
        'workbook_attributes':dict(workbook[1]),'calculation_properties':dict(calculation[1]) if calculation else None,
        'styles':styles,'shared_strings':[],'sheets':sheets}
    return book,contexts,sst_part,prefix(workbook[0])


def main_text(node):
    if local(node[0])=='rPh':return ''
    return (node[2] or '')+''.join(main_text(child) for child in node[3])


def render_book(context,parts,character_observer):
    book,sheets,sst_part,book_namespace=context;references=set();character_bytes=0
    def observe(text):
        nonlocal character_bytes
        character_bytes+=len(text.encode());need(character_bytes<=XML_BOUNDS['maximum_character_bytes_per_book'],'BOOK_CHARACTER_CAP')
        if character_observer is not None:character_observer(text)
    def allowed(node,parents):
        tags=[parent[0] for parent in parents]
        ns=book_namespace;base=[ns+name for name in ('worksheet','sheetData','row','c')]
        if len(parents)<4 or tags[:4]!=base:return False
        kind=parents[3][1].get('t')
        if node[0]==ns+'v' and tags==base:return book['kind']=='master' or kind in ('s','str')
        if node[0]==ns+'f' and tags==base:return book['kind']=='master'
        main_path=tags in (base+[ns+'is'],base+[ns+'is',ns+'r'])
        return node[0]==ns+'t' and main_path and (book['kind']=='master' or kind=='inlineStr')
    for sheet,metadata in sheets:
        tree=xml_tree(parts[sheet['part']],allowed,observe)
        need(encoded(metadata_sheet(tree))==encoded(metadata),'WORKSHEET_METADATA_CHANGED_BETWEEN_PASSES')
        data=one(tree,'sheetData')
        for output,row in zip(sheet['rows'],data[3] if data is not None else []):
            for cell,node in zip(output[1],row[3]):
                kind=cell[0].get('t');v=one(node,'v');f=one(node,'f');inline=one(node,'is')
                cell[4]=v[2] if v is not None else None
                cell[5]=[[dict(f[1]),f[2]]] if f is not None else []
                cell[6]=inline
                if kind=='s' and v is not None:
                    token=v[2];need(type(token) is str and re.fullmatch('[0-9]+',token) is not None,'SHARED_STRING_INDEX')
                    references.add(int(token))
                elif kind=='str':cell[7]=v[2] if v is not None else None
                elif kind=='inlineStr':cell[7]=main_text(inline) if inline is not None else None
    if references:
        need(sst_part is not None,'REFERENCED_SHARED_STRINGS_MISSING')
        sst_metadata=xml_tree(parts[sst_part])
        need(sst_metadata[0]==book_namespace+'sst' and max(references)<len(children(sst_metadata,'si')),'SHARED_STRING_RANGE')
        current=-1
        def selected(node,parents):
            nonlocal current
            ns=prefix(sst_metadata[0])
            if node[0]==ns+'si' and len(parents)==1:current+=1
            path=[parent[0] for parent in parents]
            return current in references and node[0]==ns+'t' and path in ([ns+'sst',ns+'si'],[ns+'sst',ns+'si',ns+'r'])
        strings=xml_tree(parts[sst_part],selected,observe)
        items=children(strings,'si');book['shared_strings']=[[index,items[index]] for index in sorted(references)]
        flattened={index:main_text(items[index]) for index in references}
        for sheet,_ in sheets:
            for _,cells in sheet['rows']:
                for cell in cells:
                    if cell[0].get('t')=='s' and cell[1]:cell[7]=flattened[int(cell[4])]
    return book


def project_books(payloads,character_observer=None):
    need(type(payloads) is dict and set(payloads)==set(BOOKS),'EXACT_TWO_BOOK_NAMESPACE')
    packages={name:opaque_package(payloads[name]) for name in BOOKS}
    # Both opaque packages and ALL selected metadata pass before any characters.
    prepared={name:prepare_book(name,payloads[name],*packages[name]) for name in BOOKS}
    books=[render_book(prepared[name],packages[name][0],character_observer) for name in BOOKS]
    return {'schema':'bouhaddou2018_master_workbooks_projection_v1',
        'representation':'XML-decoded character data; not original byte lexemes','row_fields':['attributes','cells'],
        'cell_fields':CELL_FIELDS,'formula_derived_strings_unverified':True,'books':books}


def bounded_result(report):
    candidate=streamed_json(report,393216)
    if candidate['body'] is not None:return candidate['body']
    result={key:report.get(key) for key in ('schema','protocol_sha256','metadata_contract_sha256','input_sha256',
        'approval_sha256','capture','raw_artifacts','preservation_checks','postcheck_failures')}
    result.update(passed=False,projection=None,failure={'type':'ValueError','code':'RESULT_CAP'},
        pre_publication_failure=report.get('failure'),candidate_bytes=candidate['bytes'],candidate_sha256=candidate['sha256'])
    body=encoded(result);need(len(body)<=393216,'FALSE_RESULT_CAP');return body


def identity(name):
    need(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts,'REGISTERED_RELATIVE_PATH')
    path=ROOT/name;item=path.lstat()
    need(path.resolve()==path and stat.S_ISREG(item.st_mode) and item.st_nlink==1,'REGULAR_SINGLE_LINK_FILE')
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for body in iter(lambda:stream.read(1048576),b''):digest.update(body)
    after=path.lstat()
    need((item.st_dev,item.st_ino,item.st_size,item.st_mtime_ns,item.st_mode)==
        (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_mode),'FILE_CHANGED_DURING_HASH')
    return {'bytes':item.st_size,'sha256':digest.hexdigest(),'mode':stat.S_IMODE(item.st_mode)}


def read(name):
    need(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts,'PUBLIC_JSON_PATH')
    path=ROOT/name;item=path.lstat()
    need(path.resolve()==path and stat.S_ISREG(item.st_mode) and item.st_nlink==1
        and 0<item.st_size<=1048576,'BOUNDED_JSON_KIND_BEFORE_BODY')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as stream:
        opened=os.fstat(stream.fileno())
        need(stat.S_ISREG(opened.st_mode) and opened.st_nlink==1
            and (opened.st_dev,opened.st_ino,opened.st_size)==(item.st_dev,item.st_ino,item.st_size),'OPENED_JSON_IDENTITY')
        body=stream.read(1048577)
    need(len(body)==item.st_size,'JSON_CHANGED_OR_OVERSIZED');return strict_json(body)


def contracts():
    return {'schema':PHASE+'_metadata_contract','phase':PHASE,'phase_files':list(PHASE_FILES),
        'limits':LIMITS,'partition':PARTITION,'maximum_complete_bytes':786432,
        'archive_bytes':ARCHIVE_BYTES,'archive_sha256':ARCHIVE_SHA,'directory_index':INDEX,
        'directory_index_sha256':INDEX_SHA,'directory_entries':79,'selected_members':REQUIREMENTS,
        'publisher_URL':'https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1005985.s011&type=supplementary',
        'maximum_HTTP_requests':2,'maximum_redirects':1,'retries':0,'maximum_RAM_archive_prefix_bytes':2605105,
        'archive_retained':False,'raw_mode':256,'raw_owner_uid':1000,'raw_directory_mode':448,
        'inner_ZIP_and_XML_bounds':XML_BOUNDS,'spreadsheet_namespaces':list(SHEET_NS),
        'master_selected_sheets':['gene','cellparams','tlparams'],'master_scope':'complete stored rows/cells/v/f/inline text',
        'Names_scope':'all sheets structural metadata and exactly s/str/inlineStr characters; numeric v/formula characters closed',
        'projection_schema':'bouhaddou2018_master_workbooks_projection_v1','row_fields':['attributes','cells'],
        'cell_fields':CELL_FIELDS,'rich_tree_fields':['Clark_tag','attributes','text_or_null','children'],
        'text_paths':['c/v per type scope','master c/f','c/is/t','c/is/r/t','referenced sst/si/t','referenced sst/si/r/t'],
        'representation':'XML-decoded character data; not original byte lexemes',
        'all_both_packages_and_metadata_before_characters':True,'shared_strings':'referenced indices only; ASCII decimal rawtoken retained',
        'formula_derived_strings_unverified':True,'missing_row_or_cell_reference':'retain without inferred index',
        'same_RAM_independent_outer_and_XML_audits_required':True,'projection_hash_encoding':'sorted compact ASCII JSON plus LF',
        'formula_evaluation_calls':0,'upstream_code_execution_calls':0,'automatic_identity_join_performed':False,
        'parameter_adoption':False,'new_private_bytes':0,'no_library_or_model_calls':True}


def profile_contract():return contracts()


def require_plan(plan,frozen=False):
    need(type(plan) is dict and set(plan)=={'schema','phase','status','contract','metadata_contract_sha256',
        'input_sha256','approval_sha256'} and plan['schema']==PHASE+'_plan' and plan['phase']==PHASE,
        'EXACT_PROFILE_SCHEMA')
    need(plan['status']==('FROZEN' if frozen else 'DRAFT') and encoded(plan['contract'])==encoded(contracts())
        and plan['metadata_contract_sha256']==sha(encoded(contracts())) and set(plan['input_sha256'])==set(INPUTS),
        'FROZEN_CONTRACT_AND_INPUTS')
    need(set(plan['approval_sha256'])==({ROOT_REVIEW,PEER_REVIEW} if frozen else set())
        and all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'APPROVAL_SET_AND_FIXED_PINS')
    return True


def authenticate(plan,libraries=False):
    need(libraries is False,'NO_INSTALLED_LIBRARY_ACCESS')
    require_plan(plan,frozen=plan.get('status')=='FROZEN')
    for name,checksum in plan['input_sha256'].items():need(identity(name)['sha256']==checksum,'INPUT_PIN:'+name)
    index=read(INDEX)
    need(index['passed'] is True and index['network_bytes']==ARCHIVE_BYTES and index['sha256']==ARCHIVE_SHA
        and type(index['entries']) is list and len(index['entries'])==79,'ACCEPTED_PUBLIC79_INDEX')
    for name,expected in REQUIREMENTS.items():
        rows=[row for row in index['entries'] if row['path']==name]
        need(len(rows)==1 and all(rows[0][key]==value for key,value in expected.items()),'TWO_FIXED_MEMBER_DESCRIPTORS')
    return index


def verify_approvals(plan,plan_sha,peer_sha):
    require_plan(plan,True)
    need(identity(FINAL)['sha256']==plan_sha and plan['approval_sha256'][PEER_REVIEW]==peer_sha,'FINAL_AND_PEER_SHA')
    for name,checksum in plan['approval_sha256'].items():need(identity(name)['sha256']==checksum,'APPROVAL_BYTES')
    draft,peer,root=read(DRAFT),read(PEER_REVIEW),read(ROOT_REVIEW);require_plan(draft,False)
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),'ACYCLIC_DRAFT_FREEZE')
    need(peer['passed'] is root['passed'] is True and peer['draft_sha256']==root['draft_sha256']==identity(DRAFT)['sha256']
        and peer['metadata_contract_sha256']==root['metadata_contract_sha256']==plan['metadata_contract_sha256']
        and root['peer_sha256']==peer_sha and root['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],
        'ACYCLIC_ROOT_PEER_APPROVALS')
    return True


def held(name,checksum,names):
    need(identity(name)['sha256']==checksum,'HELD_HELPER_PIN')
    namespace=runpy.run_path(str(ROOT/name),run_name='held_explicit_workbook_helpers')
    need(identity(name)['sha256']==checksum,'HELD_HELPER_CHANGED')
    return {key:namespace[key] for key in names}


def phase_inventory():
    result={};inodes=set()
    for name in PHASE_FILES:
        path=ROOT/name
        if not path.exists():need(not path.is_symlink(),'DANGLING_OWNED_FILE');continue
        item=path.lstat();inode=(item.st_dev,item.st_ino)
        need(path.resolve()==path and stat.S_ISREG(item.st_mode) and item.st_nlink==1 and inode not in inodes,
            'UNIQUE_OWNED_FILE')
        result[name]=item.st_size;inodes.add(inode)
    return result


def resources(plan=None,extra=0,pre=True,target=RESULT):
    import resource,shutil
    need(type(extra) is int and extra>=0 and target in PHASE_FILES and identity(POLICY)['sha256']==POLICY_SHA,'PENDING_POLICY_TARGET')
    policy=read(POLICY);scope=policy[PHASE+'_scope'];present=phase_inventory()
    need(scope['phase_files']==list(PHASE_FILES) and scope['maximum_complete_bytes']==786432,'EXACT18_PHASE_SCOPE')
    groups=((AUTHOR_FILES,69632),((AUDITOR,AUDITOR_TEST,SAVED_REVIEW),65536),((ROOT_PRODUCER,),24576),
        ((DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW),24576),(RAW_FILES,147456),((RESULT,),393216),
        ((FINDINGS,),16384),((CLOSURE,),8192),((LOG,EXIT),8192))
    for names,cap in groups:
        need(sum(present.get(name,0) for name in names)+(extra if target in names else 0)<=cap,'COMPONENT_PENDING_CAP')
    need(sum(present.values())+extra<=786432,'WHOLE_PENDING_CAP')
    nonphase=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file()
        and path.relative_to(ROOT).as_posix() not in PHASE_FILES)
    future=sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    need(policy['open_phases'][PHASE]['remaining_bytes']==786432,'FULL_CURRENT_RESERVE')
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    free=shutil.disk_usage(ROOT).free;usage=resource.getrusage(resource.RUSAGE_SELF)
    need(nonphase+future<=policy['maximum_project_path_visible_bytes']
        and free-future-extra>=policy['minimum_filesystem_free_bytes']
        and available>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
        and usage.ru_utime+usage.ru_stime<=30 and usage.ru_maxrss*1024<=268435456
        and os.sched_getaffinity(0)=={0},'OWNED_RESOURCE_GUARD')
    return {'phase_bytes':sum(present.values()),'project_upper':nonphase+future,'free_after_full_reserves':free-future,
        'credit_basis':'exact18 only; all closed parent bytes ordinary nonphase; all other full reserves charged'}


def failure(error):
    text=str(error)
    return {'type':type(error).__name__[:48],'code':text[:160],'complete_message_sha256':sha(text.encode(errors='replace'))}


def write_new(name,body,cap,mode=0o600,guard=True):
    need(type(body) is bytes and len(body)<=cap,'EXCLUSIVE_OUTPUT_CAP')
    if guard:resources(extra=len(body),pre=False,target=name)
    path=ROOT/name
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,mode),'wb') as stream:
        need(stream.write(body)==len(body),'OUTPUT_SHORT_WRITE');stream.flush();os.fsync(stream.fileno())


def raw_inventory():
    directory=ROOT/OUTPUT_DIR;item=directory.lstat()
    need(directory.resolve()==directory and stat.S_ISDIR(item.st_mode) and item.st_uid==1000
        and stat.S_IMODE(item.st_mode)==0o700 and {path.name for path in directory.iterdir()}<=set(BOOKS),'OWNED_BOOK_DIRECTORY')
    result={}
    for name in RAW_FILES:
        path=ROOT/name
        if not path.exists():need(not path.is_symlink(),'DANGLING_RAW_PREFIX');result[name]={'present':False};continue
        item=path.lstat();need(item.st_uid==1000 and stat.S_IMODE(item.st_mode)==0o400,'RAW_OWNER_AND_MODE')
        result[name]={'present':True,**identity(name)}
    return result


def unchanged(expected,reader):
    need(expected is not None,'BASELINE_UNAVAILABLE')
    current=reader();need(encoded(current)==encoded(expected),'PRESERVATION_MISMATCH');return current


def postchecks(checks):
    flags={};failures={}
    for name,check in checks.items():
        try:check();flags[name]=True
        except Exception as error:flags[name]=False;failures[name]=failure(error)
    return flags,failures


def main(plan_sha,peer_sha):
    import resource,signal
    started=time.monotonic();prior_handler=signal.getsignal(signal.SIGALRM)
    def expired(*_):raise TimeoutError('WORKBOOK_WORK_OR_WHOLE_WALL')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+35-time.monotonic()))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,'peer_sha256':peer_sha,
        'capture':None,'HTTP_calls':0,'selected':{},'projection':None,'projection_sha256':None,'outer_audit_sha256':None,
        'independent_audit_sha256':None,'all_public_pins_unchanged_after':False,'selected_files_unchanged_after':False,
        'archive_retained':False,'new_private_bytes':0,'upstream_code_execution_calls':0,'formula_evaluation_calls':0,
        'automatic_identity_join_performed':False,'parameter_adoption':False}
    before=raw_before=None;plan=None;authorized=False;owned_audit=None
    try:
        need(identity(FINAL)['sha256']==plan_sha,'EXTERNALLY_REQUESTED_FINAL')
        plan=read(FINAL);verify_approvals(plan,plan_sha,peer_sha);index=authenticate(plan);resources(plan,pre=True)
        report.update(metadata_contract_sha256=plan['metadata_contract_sha256'],input_sha256=plan['input_sha256'],approval_sha256=plan['approval_sha256'])
        need(all(not (ROOT/name).exists() and not (ROOT/name).is_symlink() for name in (*RAW_FILES,RESULT,SAVED_REVIEW))
            and not (ROOT/OUTPUT_DIR).exists() and not (ROOT/OUTPUT_DIR).is_symlink(),'FRESH18_NAMESPACE')
        before={name:identity(name) for name in (*INPUTS,DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW)}
        capture=held(CAPTURE_HELPER,CAPTURE_SHA,('acquire','select_members'))
        manual=held(MANUAL_HELPER,MANUAL_SHA,('_audit_bound',))
        independent=held(AUDITOR,plan['input_sha256'][AUDITOR],('audit',))
        directory=ROOT/OUTPUT_DIR;need(directory.parent.resolve()==directory.parent,'CANONICAL_OUTPUT_PARENT')
        directory.mkdir(mode=0o700);authorized=True
        report['HTTP_calls']=None
        facts,archive=capture['acquire']();report.update(capture=facts,HTTP_calls=facts['HTTP_calls'])
        need(facts['failure'] is None,'CAPTURE_FAILED')
        selected=capture['select_members'](archive,index,ARCHIVE_BYTES,ARCHIVE_SHA,SELECTED)
        outer=manual['_audit_bound'](archive,ARCHIVE_SHA,index['entries'],REQUIREMENTS,selected)
        need(outer['passed'] is True and outer['whole_bytes']==ARCHIVE_BYTES and outer['decoded_members']==2,'OUTER_AUDIT_CONTEXT')
        report['outer_audit_sha256']=sha(encoded(outer));del archive
        payloads={name.rsplit('/',1)[1]:body for name,body in selected.items()}
        book_seals={name:sha(body) for name,body in payloads.items()}
        for name in BOOKS:
            output=OUTPUT_DIR+'/'+name;write_new(output,payloads[name],SELECTED[BASE+name],0o400)
            report['selected'][BASE+name]={'output':output,**identity(output)}
        projection=project_books(payloads);projection_seal=streamed_json(projection);projection_sha=projection_seal['sha256']
        report.update(projection=projection,projection_sha256=projection_sha)
        audit=independent['audit'](payloads,projection)
        need(set(payloads)==set(BOOKS) and {name:sha(body) for name,body in payloads.items()}==book_seals
            and streamed_json(projection)['sha256']==projection_sha,'IMMUTABLE_AUDIT_INPUTS')
        owned_audit={'schema':PHASE+'_independent','passed':audit.get('passed') is True,'protocol_sha256':plan_sha,
            'auditor_sha256':plan['input_sha256'][AUDITOR],'outer_auditor_sha256':MANUAL_SHA,'outer_audit':outer,
            'audit':audit,'failure':None if audit.get('passed') is True else {'code':'XML_AUDIT_FALSE'}}
        need(audit.get('schema')==PHASE+'_xml_audit' and audit.get('whole_projection_compared') is True
            and audit.get('projection_sha256')==projection_sha and type(audit.get('projection_bytes')) is int
            and audit['projection_bytes']==projection_seal['bytes'] and type(audit.get('books')) is dict
            and set(audit['books'])==set(BOOKS) and all(type(audit['books'][name].get('bytes')) is int
                and audit['books'][name]['bytes']==len(payloads[name])
                and audit['books'][name].get('sha256')==book_seals[name] for name in BOOKS),'INDEPENDENT_XML_CONTEXT')
        audit_body=encoded(owned_audit);write_new(SAVED_REVIEW,audit_body,8192)
        report['independent_audit_sha256']=sha(audit_body)
        need(audit['passed'] is True,'INDEPENDENT_COMPLETE_XML_AUDIT')
        report['passed']=True
    except Exception as error:
        report['passed']=False;report['failure']=failure(error)
    finally:signal.setitimer(signal.ITIMER_REAL,max(.001,started+45-time.monotonic()))
    try:
        acquisition_errors={}
        if authorized:
            try:raw_before=raw_inventory();report['raw_artifacts']=raw_before
            except Exception as error:acquisition_errors['raw_baseline']=failure(error)
        def public_after():return {name:identity(name) for name in before}
        def resources_after():
            need(before is not None,'PUBLIC_BASELINE_UNAVAILABLE');return resources(plan,pre=False)
        def selected_after():
            current=unchanged(raw_before,raw_inventory)
            need(all(identity(row['output'])=={key:row[key] for key in ('bytes','sha256','mode')}
                for row in report['selected'].values()),'SELECTED_PUBLISHED_IDENTITY')
            return current
        def whole_wall():
            elapsed=float(time.monotonic()-started);need(math.isfinite(elapsed) and elapsed<45,'WHOLE_WORKBOOK_WALL')
            report['elapsed_seconds']=elapsed
        flags,errors=postchecks({'public':lambda:unchanged(before,public_after),
            'raw':selected_after,'resources':resources_after,'whole_wall':whole_wall})
        errors.update(acquisition_errors);report.update(preservation_checks=flags,postcheck_failures=errors)
        report['all_public_pins_unchanged_after']=flags['public'];report['selected_files_unchanged_after']=flags['raw']
        if not all(flags.values()):
            report['passed']=False
            if report['failure'] is None:report['failure']=next(iter(errors.values()))
        if report['passed']:
            try:
                need(set(report['selected'])==set(SELECTED) and all(identity(row['output'])=={key:row[key]
                    for key in ('bytes','sha256','mode')} for row in report['selected'].values()),'FINAL_TWO_BOOK_BINDING')
                need(identity(SAVED_REVIEW)['sha256']==report['independent_audit_sha256'],'FINAL_AUDIT_BINDING')
            except Exception as error:
                report['passed']=False;report['final_binding_failure']=failure(error)
                if report['failure'] is None:report['failure']=failure(error)
        body=bounded_result(report);write_new(RESULT,body,393216)
        return strict_json(body)['passed']
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,prior_handler)


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3:raise SystemExit('FINAL_SHA PEER_SHA required')
    raise SystemExit(0 if main(sys.argv[1],sys.argv[2]) else 1)
