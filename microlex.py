"""MICROLEX v1. Deterministic zlib container for dense mixed-precision tensors."""
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib
import numpy as np

MAGIC = b'MLEX\x01'
LIMIT = 8_000_000

def section(w, bits=4, group=1):
    w = np.asarray(w, dtype='<f4')
    if w.ndim == 1:
        return [list(w.shape), 32, 0], w.tobytes()
    rows, width = w.shape
    group = min(rows, group)
    peaks = np.maximum.reduceat(abs(w).max(axis=1), np.arange(0, rows, group))
    bound = (1 << (bits-1))-1
    scales = np.maximum(peaks / bound, 2**-24).astype('<f2')
    q = np.rint(w / scales.astype('f4').repeat(group)[:rows,None]).clip(-bound,bound)
    values = q.astype('i1').view('u1').ravel()
    if bits == 4:
        values = np.pad(values & 15,(0,len(values)%2))
        values = values[::2] | (values[1::2]<<4)
    elif bits != 8:
        raise ValueError('unsupported precision')
    return [list(w.shape),bits,group], scales.tobytes()+values.tobytes()

def encode(config, sections):
    meta=dict(config,tensors={k:s for k,(s,_) in sections.items()})
    header=json.dumps(meta,separators=(',',':'),ensure_ascii=False).encode()
    raw=struct.pack('<I',len(header))+header+b''.join(b for _,b in sections.values())
    payload=zlib.compress(raw,9)
    return MAGIC+hashlib.sha256(payload).digest()+payload

def decode(blob):
    if len(blob)>LIMIT or blob[:5]!=MAGIC or hashlib.sha256(blob[37:]).digest()!=blob[5:37]:
        raise ValueError('invalid header or checksum')
    stream=zlib.decompressobj()
    raw=stream.decompress(blob[37:],LIMIT)
    if not stream.eof or stream.unused_data or len(raw)<4:
        raise ValueError('invalid compressed payload')
    n,=struct.unpack_from('<I',raw)
    offset=4+n
    if offset>len(raw): raise ValueError('invalid metadata length')
    meta=json.loads(raw[4:offset])
    weights={}
    accounting={}
    for key,(shape,bits,group) in meta['tensors'].items():
        if len(shape) not in (1,2) or any(type(x)!=int or x<=0 for x in shape):
            raise ValueError('invalid shape')
        count=math.prod(shape)
        if count>1_000_000: raise ValueError('tensor too large')
        start=offset
        if bits==32 and group==0:
            weights[key]=np.frombuffer(raw,'<f4',count,offset).reshape(shape)
            offset+=4*count
        else:
            if len(shape)!=2 or bits not in (4,8) or not 1<=group<=shape[0]:
                raise ValueError('invalid quantization descriptor')
            groups=(shape[0]+group-1)//group
            scales=np.frombuffer(raw,'<f2',groups,offset).astype('f4')
            offset+=2*groups
            size=(count*bits+7)//8
            data=np.frombuffer(raw,'u1',size,offset)
            offset+=size
            if bits==4:
                q=np.empty(size*2,'i1')
                q[::2]=data&15
                q[1::2]=data>>4
                q[q>=8]-=16
            else: q=data.view('i1')
            weights[key]=q[:count].reshape(shape)*scales.repeat(group)[:shape[0],None]
        accounting[key]=offset-start
    if offset!=len(raw): raise ValueError('trailing bytes')
    return meta,weights,dict(header=37,compressed_payload=len(blob)-37,total=len(blob),
                              expanded_metadata=4+n,expanded_tensors=accounting)

def load(path):
    path=Path(path)
    if path.stat().st_size>LIMIT: raise ValueError('oversized file')
    return decode(path.read_bytes())
