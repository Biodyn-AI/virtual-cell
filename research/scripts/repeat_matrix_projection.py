"""Read selected raw counts without decoding values outside the requested rectangle."""
import argparse
import ctypes
from decimal import Decimal, InvalidOperation
from functools import cache
import gzip
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
import zlib

import numpy as np


BLOCK_SIZE = 4 << 20
MAX_INT = 2**31-1


def _indices(request,limit):
    indices = np.asarray(request)
    if (indices.ndim!=1 or (indices.size and (indices.dtype.kind not in 'ui'
            or indices.min()<0 or indices.max()>=limit or len(np.unique(indices))!=len(indices)))):
        raise ValueError('Expected distinct zero-based indices within matrix bounds')
    return indices.astype(np.int32)


def _unsigned(token):
    digits = token.removeprefix(b'+')
    if not digits.isdigit():
        raise ValueError('Expected a nonnegative integer')
    return int(digits)


def _real_count(token):
    """Decimal construction is exact even beyond floating point or context precision."""
    if not re.fullmatch(rb'\+?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token):
        raise ValueError('Expected a nonnegative decimal')
    try:
        value = Decimal(token.decode('ascii'))
    except InvalidOperation as error:
        raise ValueError('Invalid decimal') from error
    if value>MAX_INT or value!=value.to_integral_value():
        raise ValueError('Expected an exact nonnegative int32 count')
    return int(value)


def _python_scan(block,row_index,col_index,output,real=False):
    count = 0
    for line in block.split(b'\n'):
        if not line.strip() or line.lstrip().startswith(b'%'):
            continue
        row,col,value = line.split()
        i,j = _unsigned(row)-1,_unsigned(col)-1
        if not (0<=i<len(row_index) and 0<=j<len(col_index)):
            raise ValueError('Invalid coordinate')
        count += 1
        r,c = row_index[i],col_index[j]
        if r>=0 and c>=0:
            if output[c,r]!=-1:
                raise ValueError('Duplicate requested coordinate')
            number = _real_count(value) if real else _unsigned(value)
            if number>MAX_INT:
                raise ValueError('Count outside int32 range')
            output[c,r] = number
    return count


_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static int space(unsigned char c) {
    return c==' ' || c=='\t' || c=='\r' || c=='\f' || c=='\v';
}

static int number(const char **cursor, const char *limit) {
    const char *p = *cursor;
    if (p<limit && *p=='+') ++p;
    if (p==limit || *p<'0' || *p>'9') return -1;
    int64_t n = 0;
    do {
        n = 10*n + (*p++ - '0');
        if (n>INT32_MAX) return -1;
    } while (p<limit && *p>='0' && *p<='9');
    if (p<limit && !space(*p)) return -1;
    while (p<limit && space(*p)) ++p;
    *cursor = p;
    return (int)n;
}

int64_t scan(const char *p, size_t size, int rows, int cols, const int32_t *markers,
             const int32_t *cells, size_t width, int32_t *out,
             int (*decimal_count)(const char *, size_t)) {
    const char *stop = p+size;
    int64_t seen = 0;
    while (p<stop) {
        const char *end = memchr(p, '\n', stop-p);
        if (!end) end = stop;
        const char *next = end<stop ? end+1 : end;
        while (p<end && space(*p)) ++p;
        if (p<end && *p!='%') {
            int i = number(&p,end);
            int j = number(&p,end);
            if (i<1 || i>rows || j<1 || j>cols || p==end) return -1;
            int r = markers[i-1], c = cells[j-1];
            if (r>=0 && c>=0) {
                int32_t *dest = out + (size_t)c*width + r;
                if (*dest!=-1) return -2;
                int value = number(&p,end);
                /* number leaves p untouched on failure. Only selected real tokens
                   outside the integer fast path need Python's exact decimal parser. */
                if (value<0 && decimal_count) {
                    const char *token = p;
                    while (p<end && !space(*p)) ++p;
                    value = decimal_count(token,p-token);
                    while (p<end && space(*p)) ++p;
                }
                if (value<0) return -3;
                *dest = value;
            } else {
                /* Check only the boundary of the masked token. */
                while (p<end && !space(*p)) ++p;
                while (p<end && space(*p)) ++p;
            }
            if (p!=end) return -1;
            ++seen;
        }
        p = next;
    }
    return seen;
}
"""


@ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)
def _decimal_count(start,size):
    try:
        return _real_count(ctypes.string_at(start,size))
    except ValueError:
        return -1


@cache
def _parser():
    """Compile once in a private temporary directory. No project binaries are installed."""
    compiler = shutil.which('cc')
    if not compiler:
        return None
    # Keep macOS headers and linker from the same SDK even under Conda.
    command = ['xcrun','--sdk','macosx','cc'] if sys.platform=='darwin' else [compiler]
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder)/'projection.so'
        subprocess.run([*command,'-x','c','-O3','-shared','-fPIC','-o',str(library),'-'],
                       input=_SOURCE.encode(),check=True)
        scan = ctypes.CDLL(str(library)).scan
    ints = np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    scan.argtypes = [ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,
                     ints,ints,ctypes.c_size_t,ints,ctypes.c_void_p]
    scan.restype = ctypes.c_int64
    return scan


def _scan(block,row_index,col_index,output,real=False):
    parser = _parser()
    if parser is None:
        return _python_scan(block,row_index,col_index,output,real)
    count = parser(block,len(block),len(row_index),len(col_index),row_index,col_index,
                   output.shape[1],output,_decimal_count if real else None)
    if count<0:
        raise ValueError({-1:'Invalid coordinate or row',-2:'Duplicate requested coordinate',
                          -3:'Expected nonnegative int32 count'}[count])
    return count


def project(path,shape,markers,cells):
    """Project a gzipped integer or real Matrix Market file to exact cell × marker counts."""
    dims = np.asarray(shape)
    if dims.shape!=(2,) or dims.dtype.kind not in 'ui' or dims.min()<0 or dims.max()>MAX_INT:
        raise ValueError('Expected a pair of nonnegative dimensions')
    rows,cols = map(int,dims)
    markers,cells = _indices(markers,rows),_indices(cells,cols)
    try:
        with gzip.open(path,'rb') as stream:
            header = stream.readline().lower().split()
            if (len(header)!=5 or header[:3]!=b'%%matrixmarket matrix coordinate'.split()
                    or header[3] not in (b'integer',b'real') or header[4]!=b'general'):
                raise ValueError('Expected Matrix Market coordinate integer or real general')
            real = header[3]==b'real'
            for line in stream:
                if line.strip() and not line.lstrip().startswith(b'%'):
                    n,m,expected = map(_unsigned,line.split())
                    break
            else:
                raise ValueError('Missing matrix dimensions')
            if (n,m)!=(rows,cols):
                raise ValueError('Matrix shape mismatch')
            row_index = np.full(rows,-1,dtype=np.int32)
            col_index = np.full(cols,-1,dtype=np.int32)
            row_index[markers] = np.arange(len(markers))
            col_index[cells] = np.arange(len(cells))
            # The sentinel detects duplicates even when the first explicit value is zero.
            output = np.full((len(cells),len(markers)),-1,dtype=np.int32)
            seen = 0
            while block:=stream.read(BLOCK_SIZE):
                if not block.endswith(b'\n'):
                    block += stream.readline()
                seen += _scan(block,row_index,col_index,output,real)
            if seen!=expected:
                raise ValueError('Matrix Market entry count mismatch')
    except (gzip.BadGzipFile,EOFError,zlib.error) as error:
        raise ValueError('Invalid gzip stream') from error
    output[output<0] = 0
    return output


def benchmark(entries):
    """Measure projection only on a temporary, unsorted synthetic count file."""
    rng = np.random.default_rng(42)
    templates = []
    for _ in range(64):
        positions = rng.choice(30000,500,replace=False)+1
        values = rng.integers(1,200,len(positions))
        templates.append(b''.join(b'%d @ %d\n'%(i,v) for i,v in zip(positions,values)))
    columns = (entries+499)//500
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'synthetic.mtx.gz'
        with gzip.open(path,'wb',compresslevel=1) as stream:
            stream.write(b'%%MatrixMarket matrix coordinate integer general\n')
            stream.write(f'30000 {columns} {entries}\n'.encode())
            for col in range(columns):
                lines = templates[col%len(templates)]
                if entries-500*col<500:
                    lines = b''.join(lines.splitlines(keepends=True)[:entries-500*col])
                stream.write(lines.replace(b'@',str(col+1).encode()))
        start = perf_counter()
        project(path,(30000,columns),range(27),range(min(896,columns)))
        elapsed = perf_counter()-start
        print(f'{entries:,} synthetic rows in {elapsed:.3f} s ({entries/elapsed/1e6:.2f} M rows/s)')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--benchmark',type=int,required=True)
    args = cli.parse_args()
    if args.benchmark<=0:
        cli.error('Choose a positive number of synthetic rows')
    benchmark(args.benchmark)
