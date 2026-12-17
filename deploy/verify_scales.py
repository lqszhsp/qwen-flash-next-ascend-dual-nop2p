"""Read only scale slices; test signed W4 products across all observed scale codes."""
import hashlib
import json
from pathlib import Path
import numpy as np

import sys
MODEL = Path(sys.argv[1]) if __name__=='__main__' else None


def compare(bits):
    scales = (bits.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(scales).all():
        raise ValueError('nonfinite scale')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        half = scales.astype(np.float16)
        codes = np.arange(-8, 8, dtype=np.float32)
        ref = scales[:, None] * codes
        alt = (half[:, None] * codes.astype(np.float16)).astype(np.float32)
    diff = ref.view(np.uint32) != alt.view(np.uint32)
    return dict(unique=len(bits), pairs=diff.size, mismatch=int(diff.sum()),
                min=float(scales.min()), max=float(scales.max()),
                subnormal_or_underflow=int(((scales != 0) & (np.abs(half) < np.finfo(np.float16).tiny)).sum()),
                overflow=int((~np.isfinite(alt)).sum()))


def scan():
    stats = {}
    expected = {f'model.language_model.layers.{i}.mlp.experts.{p}.weight_scale':p
                for i in range(48) for p in ('gate_up_proj','down_proj')}
    for i in range(96):
        path = MODEL/f'experts-{i:03d}.safetensors'
        with path.open('rb') as src:
            length = int.from_bytes(src.read(8), 'little')
            if not 0 < length < 65536:
                raise ValueError('header')
            header = json.loads(src.read(length))
            name, = [k for k in header if k.endswith('.weight_scale')]
            proj = expected.pop(name)
            meta = header[name]
            lo, hi = meta['data_offsets']
            shape = [512,40,1280] if proj == 'gate_up_proj' else [512,10,2560]
            if meta['dtype'] != 'BF16' or meta['shape'] != shape or hi-lo != 2*np.prod(shape):
                raise ValueError(name)
            src.seek(8+length+lo)
            buf = src.read(hi-lo)
            if len(buf) != hi-lo:
                raise ValueError('short scale')
        counts, hashes = stats.setdefault(proj,(np.zeros(65536,dtype=np.int64),{}))
        hashes[path.name] = hashlib.sha256(buf).hexdigest()
        for block in np.array_split(np.frombuffer(buf,dtype='<u2'),32):
            counts += np.bincount(block,minlength=65536)
    if expected:
        raise ValueError('incomplete layer coverage')
    return {proj:dict(sha256=hashes, count=int(counts.sum()),
                      domain=compare(np.flatnonzero(counts)))
            for proj,(counts,hashes) in stats.items()}


if __name__ == '__main__':
    if not __debug__:raise SystemExit("Run without -O")
    result=scan()
    for proj,info in result.items():
        stats=info['domain']
        print(proj,stats,file=sys.stderr)
        if stats['mismatch'] or stats['overflow'] or stats['subnormal_or_underflow']:
            raise SystemExit('Scale domain mismatch')
    expected=json.loads(Path(__file__).with_name('scale-fingerprints.json').read_text())
    if {p:s['sha256'] for p,s in result.items()}!=expected:
        raise SystemExit('Unrecognized checkpoint scale fingerprints')
    print('Scale domain verified')
