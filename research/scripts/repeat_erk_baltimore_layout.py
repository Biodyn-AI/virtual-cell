"""Read the identifiers and dimensions in the actual deposited EGF MATLAB structure."""
import hashlib
import json
import mmap
import struct
import zlib
from pathlib import Path
import numpy as np

def element(blob, pos):
    value, size = struct.unpack_from("<II",blob,pos)
    if value >> 16:
        return value & 65535, value >> 16, pos + 4, pos + 8
    return value, size, pos + 8, pos + 8 + ((size+7)//8)*8

def matrix(blob, at):
    tag, _, start, end = element(blob,at)
    if tag != 14:
        raise ValueError("Expected MATLAB matrix")
    flag, _, flags, cursor = element(blob,start)
    if flag != 6:
        raise ValueError("Missing MATLAB flags")
    cls = blob[flags]
    _, n, dims, cursor = element(blob,cursor)
    shape = struct.unpack_from("<"+"i"*(n//4),blob,dims)
    _, n, name, cursor = element(blob,cursor)
    name = bytes(blob[name:name+n]).decode()
    if cls != 2:
        kind,n,data,_ = element(blob,cursor)
        return end, shape, name, (kind, n, data)
    _,_,where,cursor=element(blob,cursor)
    width=struct.unpack_from("<i",blob,where)[0]
    _,length,fields,cursor=element(blob,cursor)
    names=[bytes(blob[k:k+width]).split(b"\x00")[0].decode() for k in range(fields,fields+length,width)]
    if np.prod(shape)!=1:
        raise ValueError("Expected a single physical condition structure")
    children={}
    for key in names:
        next_cursor,sh,nm,detail=matrix(blob,cursor)
        children[key]=(sh,detail);cursor=next_cursor
    if cursor!=end:
        raise ValueError("Nested MATLAB matrix did not consume its envelope")
    return end, shape, name, children

def qualify(directory):
    raw=directory/"inputs.mat";expected="ed885f011e8b1591ad72a089017908f9cc3b92982a8994dda4654a377fb9ef51"
    with raw.open("rb") as inp:
        if hashlib.file_digest(inp,"sha256").hexdigest()!=expected:
            raise ValueError("Original Git LFS object changed")
        inp.seek(128)
        tag,n=struct.unpack("<II",inp.read(8))
        if tag!=15 or n!=raw.stat().st_size-136:raise ValueError("Invalid original compressed matrix")
        decoded=directory/"original_payload.mat5"
        partial=decoded.with_suffix(".partial")
        decompressor=zlib.decompressobj()
        with partial.open("wb") as out:
            for chunk in iter(lambda:inp.read(256*1024),b""):out.write(decompressor.decompress(chunk))
            out.write(decompressor.flush())
        if not decompressor.eof:raise ValueError("Truncated original compressed matrix")
        partial.replace(decoded)
    with decoded.open("rb") as source,mmap.mmap(source.fileno(),0,access=mmap.ACCESS_READ) as blob:
        end,shape,name,conditions=matrix(blob,0)
        if end!=len(blob) or name!="inputs":raise ValueError("Unexpected top-level envelope")
        offsets={}
        for condition,(_,levels) in conditions.items():
            shape,content=levels["ERKAct"]
            if content[0]!=9 or content[1]!=np.prod(shape)*8:raise ValueError("Unrecognised native ERK numeric type")
            info={"rows":shape[0],"numeric_frames":shape[1],"erk_native_payload_offset":content[2],"available_fields":list(levels)}
            # Only the well, cell and physical position metadata are evaluated here.
            for field in ("Pos","CellId"):
                vec_shape,(tag,length,pos)=levels[field]
                # This deposit uses uint8 field positions and uint16 trajectory IDs.
                native_type = {2: np.dtype("u1"), 4: np.dtype("<u2"), 9: np.dtype("<f8")}.get(tag)
                if native_type is None or length!=int(np.prod(vec_shape))*native_type.itemsize:
                    raise ValueError("Unrecognised metadata dtype")
                vec=np.ndarray(vec_shape,dtype=native_type,buffer=blob,offset=pos,order="F")
                v=np.unique(vec,return_counts=True)
                info[field+"_unique"]=len(v[0])
                if field=="Pos":info["rows_in_each_position"]={str(int(a)):int(b) for a,b in zip(*v)}
                del vec
            offsets[condition]=info
        report={"published_sha256":expected,"conditions":offsets,"native_frequency_minutes":5,"source":"regotlab/MAP3K-signaling inputs.mat",
                "stimulus_frame":"not explicitly located in this numeric matrix","activity_values_read":False}
        (directory/"original_layout.json").write_text(json.dumps(report,indent=2)+'\n')
        print('Original metadata',len(offsets),'conditions;',offsets['EGF10ng']['rows'],'wild-type EGF rows',offsets['EGF10ng']['numeric_frames'],'frames',flush=True)

if __name__=="__main__":
    qualify(Path(__file__).parent)
