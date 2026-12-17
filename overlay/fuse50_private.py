"""Checked private Fuse50 interface. The registered TGR op remains the reference."""
import ctypes as C
import json,hashlib,struct
from pathlib import Path

P,U,Q=C.c_void_p,C.c_uint32,C.c_uint64
class Binary(C.Structure):
    _fields_=[('magic',U),('version',U),('data',P),('size',Q)]
class Args(C.Structure):
    _fields_=[('args',P),('host',P),('size',U),('addr',U),('offset',U),('count',C.c_uint16),
              ('tiling',C.c_uint8),('nocopy',C.c_uint8),('reserved',C.c_uint8*4)]
def sha(b):return hashlib.sha256(b).hexdigest()

BF16='torch.bfloat16'
GENERIC='25f1c52358a87d77f2506629fbae54916ba38b1aae8f083ab0ab4326ef7c06e5'
POOL='2efefe47a49259fba0843e786a574f15794ed9a5b517feb0ea5dbb14e46c2891'
FUSED='ab58834a058751592ac9bc25ebc15cf5c40ffe322d5728461045f715262ac311'
TILING=struct.pack('<qq16If10I4x',1,1,1,10240,320,2560,4,20,64,1,32,64,32,256,2,1,1,62,
                   1e-6,1,10,324,336,0,0,0,0,0,0x46353031)
TILING_HASH='6a095dd83ba7257da87a83833336cf7afa2dbf18ff9f3015e553c3e340190f69'
# CANN system reservation + host-sized TGR scratch; align the total to 4 KiB.
HOST_BYTES=2*10240+2*320+2*64*(320+4)*4+2*64*336*4*10+2*10240
WORK=(16*1024*1024+HOST_BYTES+4095)//4096*4096
assert HOST_BYTES==1927808 and WORK==18706432
SPECS=(
    ('hidden',(1,1,10240),BF16,2), ('wd',(320,10240),BF16,2),
    ('wu',(10240,320),BF16,2), ('wg',(4,10240),BF16,2),
    ('gamma',(10240,),'torch.float32',4), ('mixed',(1,1,2560),BF16,2),
    ('inject',(1,1,4),BF16,2), ('block',(1,2560),BF16,2),
    ('gate',(1,4),BF16,2), ('out',(1,1,10240),BF16,2),
    ('work',(WORK,),'torch.uint8',1), ('tiling',(128,),'torch.uint8',1))

def validate(parts,device):
    if not __debug__: raise RuntimeError('checks required')
    assert len(parts)==len(SPECS) and str(device) in ('npu:0','npu:1')
    spans=[]
    for t,(name,shape,dtype,unit) in zip(parts,SPECS,strict=True):
        assert tuple(t.shape)==shape and str(t.dtype)==dtype and t.element_size()==unit,name
        assert t.device==device and t.is_contiguous() and not t.requires_grad,name
        start=t.data_ptr()
        nbytes=t.numel()*unit
        assert start>0 and start%32==0 and start+nbytes<2**64,name
        assert all(start>=b or start+nbytes<=a for a,b in spans),name
        spans.append((start,start+nbytes))
    return tuple(a for a,b in spans)

class Kernel:
    def __init__(self, path):
        assert __debug__ and C.sizeof(Binary)==24 and C.sizeof(Args)==40
        assert len(TILING)==128 and sha(TILING)==TILING_HASH
        code=path.read_bytes()
        expected={'pool.o':POOL,'candidate.o':FUSED}[path.name]
        assert sha(code)==expected
        meta=json.loads(path.with_suffix('.json').read_text())
        assert meta['sha256']==expected and meta['coreType']=='MIX' and meta['intercoreSync']==1
        entry,=[t for t in meta['kernelList'] if t['tilingKey']==14]
        assert entry['kernelType']=='MIX_AIC' and entry['crossCoreSync']==1 and entry['taskRation']=='1:1'
        self.lib=C.CDLL('libruntime.so')
        self.blob=C.create_string_buffer(code)
        self.desc=Binary(0x43554245,0,C.addressof(self.blob),len(code))
        self.handle=P()
        self.sync,self.size=Q(),U()
        self.call('rtGetC2cCtrlAddr',C.byref(self.sync),C.byref(self.size))
        assert self.sync.value and self.size.value
        self.call('rtRegisterAllKernel',C.byref(self.desc),C.byref(self.handle))
        assert self.handle.value
    def call(self,name,*args):
        rc=getattr(self.lib,name)(*args)
        if rc:raise RuntimeError((name,rc))
    def launch(self,parts,stream):
        assert stream and self.handle.value
        addrs=validate(parts,parts[0].device)
        params=(Q*13)(self.sync.value,*addrs)
        args=Args(C.addressof(params),None,C.sizeof(params))
        self.call('rtKernelLaunchWithHandle',self.handle,Q(14),U(20),C.byref(args),None,P(stream),None)
    def close(self):
        self.call('rtDevBinaryUnRegister',self.handle)
        self.handle=P()
