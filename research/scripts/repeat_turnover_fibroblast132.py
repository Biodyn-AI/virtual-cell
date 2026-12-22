"""Reconstruct observed old-isotope fractions in two independent fibroblast laboratories."""
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache
import base64
import csv
import json
import re
import sqlite3
import warnings
import xml.etree.ElementTree as ET

import numpy as np


def fraction(light,heavy):
    try:
        light,heavy=float(light),float(heavy)
    except (ValueError,TypeError):
        return None
    if not np.isfinite([light,heavy]).all() or min(light,heavy)<=0:
        return None
    return light/(light+heavy)


def copenhagen(path,roster,ids,symbols):
    index={gene:i for i,gene in enumerate(ids)}
    physical=sorted(roster)
    rows_by_injection={run:defaultdict(list) for group in roster.values() for run in group}
    aliases={key:set(value) for key,value in symbols.items()}
    total=0
    source=nullcontext(path) if hasattr(path,'read') else path.open(encoding='utf-8-sig',newline='')
    with source as stream:
        reader=csv.DictReader(stream,delimiter='\t')
        for sample in reader:
            total+=1
            names={token.strip() for token in sample['PG.Genes'].split(';') if token.strip()}
            if len(names)!=1:
                continue
            symbol=names.pop()
            mapped=aliases.get(symbol,{symbol})
            if len(mapped)!=1:
                continue
            gene=next(iter(mapped))
            if gene not in index:
                continue
            for group in roster.values():
                for run,channels in group.items():
                    observed=fraction(sample[channels['1']],sample[channels['2']])
                    if observed is not None:
                        rows_by_injection[run][gene].append(observed)
    cultures=np.full((len(ids),len(physical)),np.nan)
    for column,occasion in enumerate(physical):
        injections=np.full((len(ids),len(roster[occasion])),np.nan)
        for number,run in enumerate(sorted(roster[occasion])):
            for gene,values in rows_by_injection[run].items():
                injections[index[gene],number]=np.median(values)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            cultures[:,column]=np.nanmedian(injections,axis=1)
    return cultures,dict(physical=physical,protein_rows=total,nested_injections={r:len(g) for r,g in rows_by_injection.items()})


@lru_cache(maxsize=1)
def skyline_transition_data():
    """Read the fields needed here from ProteoWizard's SkylineDocument.proto."""
    from google.protobuf.descriptor_pb2 import FileDescriptorProto, FieldDescriptorProto as Field
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message_factory import GetMessageClass
    schema=FileDescriptorProto(name='skyline_ms2_subset.proto',syntax='proto3')
    # Field numbers and wire types are fixed by ProteoWizard. The protobuf
    # library skips unrelated metadata and keeps the original measured floats.
    peak=schema.message_type.add(name='Peak')
    peak.field.add(name='replicate_index',number=1,type=Field.TYPE_INT32)
    peak.field.add(name='file_index',number=2,type=Field.TYPE_INT32)
    peak.field.add(name='area',number=9,type=Field.TYPE_FLOAT)
    peak.field.add(name='optimization_step',number=23,type=Field.TYPE_SINT32)
    results=schema.message_type.add(name='Results')
    results.field.add(name='peaks',number=1,type=Field.TYPE_MESSAGE,type_name='.Peak',label=Field.LABEL_REPEATED)
    transition=schema.message_type.add(name='Transition')
    transition.field.add(name='ion_type',number=24,type=Field.TYPE_ENUM,type_name='.IonType')
    types=schema.enum_type.add(name='IonType')
    for code,ion in enumerate(('unknown','a','b','c','x','y','z','precursor','custom','zH','zHH')):
        types.value.add(name=ion,number=code)
    transition.field.add(name='results',number=26,type=Field.TYPE_MESSAGE,type_name='.Results')
    transition.field.add(name='not_quantitative',number=31,type=Field.TYPE_BOOL)
    data=schema.message_type.add(name='TransitionData')
    data.field.add(name='transitions',number=1,type=Field.TYPE_MESSAGE,type_name='.Transition',label=Field.LABEL_REPEATED)
    return GetMessageClass(DescriptorPool().Add(schema).message_types_by_name['TransitionData'])


def fragment_area(precursor,replicate,replicate_index=None):
    """Use the native total fragment area, or reconstruct it from quantitative MS2 transitions."""
    for peak in precursor.findall('precursor_results/precursor_peak'):
        if peak.get('replicate')==replicate and 'total_area_fragment' in peak.attrib:
            return float(peak.get('total_area_fragment'))
    seen=[]
    binary=precursor.findtext('transition_data')
    if binary:
        if replicate_index is None:
            raise ValueError('Missing Skyline acquisition index for binary transitions')
        data=skyline_transition_data().FromString(base64.b64decode(binary))
        for transition in data.transitions:
            if transition.ion_type==7 or transition.not_quantitative:
                continue
            peaks=[p for p in transition.results.peaks if p.replicate_index==replicate_index and p.optimization_step==0]
            if len(peaks)>1 or any(p.file_index!=0 for p in peaks):
                raise ValueError('Expected one file for the designated physical harvest')
            if peaks:seen.append(peaks[0].area)
        return sum(seen) if seen else None
    for transition in precursor.findall('transition'):
        if transition.get('fragment_type')=='precursor' or transition.get('quantitative','true')=='false':
            continue
        peaks=[p for p in transition.findall('transition_results/transition_peak') if p.get('replicate')==replicate]
        if len(peaks)>1:
            raise ValueError('Duplicate result for a native fragment and sample')
        if peaks and peaks[0].get('area'):
            seen.append(float(peaks[0].get('area')))
    return sum(seen) if seen else None


def paired_backbones(peaks,mapping,ids):
    by_modification=defaultdict(list)
    for (sequence,modified,_charge),isotopes in peaks.items():
        value=fraction(isotopes.get('light'),isotopes.get('heavy'))
        if value is not None:
            by_modification[(sequence,modified)].append(value)
    backbones=defaultdict(list)
    for (sequence,_),values in by_modification.items():
        backbones[sequence].append(float(np.median(values)))
    per_gene=defaultdict(list)
    for sequence,values in backbones.items():
        genes=mapping.get(sequence,set())
        if len(genes)==1:
            per_gene[next(iter(genes))].append(float(np.median(values)))
    observed=np.array([np.median(per_gene[g]) if g in per_gene else np.nan for g in ids])[:,None]
    return observed,dict(charge_records=len(peaks),paired_modified=len(by_modification),paired_all_backbones=len(backbones),
        unique_paired_backbones=sum(len(r) for r in per_gene.values()),unique_genes=len(per_gene),measurable=int(np.isfinite(observed).sum()))


def philadelphia_sky(path,replicate):
    peaks={}
    replicates=[]
    previous='';count=0
    source=nullcontext(path) if hasattr(path,'read') else path.open('rb')
    with source as resource:
        for event,elem in ET.iterparse(resource,events=('start','end')):
            if event=='start':
                if elem.tag=='protein' or elem.tag=='peptide_list':
                    previous=elem.get('name','')
                continue
            if elem.tag!='peptide':
                if elem.tag=='replicate':
                    replicates.append(elem.get('name'))
                if elem.tag in ('protein','peptide_list'):
                    elem.clear()
                continue
            count+=1
            sequence=elem.get('sequence')
            modified=elem.get('modified_sequence',sequence)
            if not sequence or elem.get('decoy','false')=='true' or previous.lower().startswith('decoy'):
                elem.clear()
                continue
            for precursor in elem.findall('precursor'):
                isotope=precursor.get('isotope_label','light')
                if isotope not in ('light','heavy'):
                    continue
                index=replicates.index(replicate) if replicate in replicates else None
                area=fragment_area(precursor,replicate,index)
                if area is None:
                    continue
                key=(sequence,modified,int(precursor.get('charge')))
                channels=peaks.setdefault(key,{})
                if isotope in channels and channels[isotope]!=area:
                    raise ValueError('Conflicting native peptide and charge measurements')
                channels[isotope]=area
            elem.clear()
    if not peaks:
        raise ValueError('No native Skyline fragments decoded for the exact physical replicate')
    return peaks,count


def library_mapping(path,accessions):
    # EncyclopeDIA's peptide-to-protein table is a relation independent of the
    # receiving isotope areas. Discard peptides with unmapped protein assignments.
    mapping=defaultdict(set)
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        table='peptideToProtein'
        columns={row[1].lower():row[1] for row in db.execute('pragma table_info('+table+')')}
        if 'peptideseq' not in columns or 'isdecoy' not in columns or 'proteinaccession' not in columns:
            raise ValueError(('Unknown original EncyclopeDIA mapping schema',columns))
        for seq,accession,decoy in db.execute('select PeptideSeq,ProteinAccession,isDecoy from peptideToProtein'):
            if decoy:
                continue
            for item in re.split(r'[;\s]+',accession.strip()):
                code=item.split('|')[1] if '|' in item else item
                code=code.split('-')[0]
                mapping[seq].add(accessions.get(code,'unmapped:'+code))
    return mapping
