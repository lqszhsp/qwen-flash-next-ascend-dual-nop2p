"""Fan24: one contiguous page per non-speculative TP2 decode. Keep runtime objects alive."""
import ctypes as C
import hashlib
from pathlib import Path
import torch

P,U,Q=C.c_void_p,C.c_uint32,C.c_uint64
class Binary(C.Structure):
    _fields_=[('magic',U),('version',U),('data',P),('size',Q)]
class Args(C.Structure):
    _fields_=[('args',P),('host',P),('size',U),('addr',U),('offset',U),('count',C.c_uint16),
              ('tiling',C.c_uint8),('nocopy',C.c_uint8),('reserved',C.c_uint8*4)]

HASH='48d05a420ed4dd2096fdc3532fb715e172aeff9637db0d80a4ec5cdbd3165402'
class Fan:
    def __init__(self, device):
        obj=Path('/opt/grid50/fan24.o').read_bytes()
        assert hashlib.sha256(obj).hexdigest()==HASH and C.sizeof(Args)==40
        self.blob=C.create_string_buffer(obj)
        self.desc=Binary(0x41415246,0,C.addressof(self.blob),len(obj))
        self.handle=P()
        self.lib=C.CDLL('libruntime.so')
        self.overflow=torch.zeros(64,device=device,dtype=torch.uint8)
        rc=self.lib.rtRegisterAllKernel(C.byref(self.desc),C.byref(self.handle))
        if rc or not self.handle.value:raise RuntimeError(('fan24 registration',rc))
    def launch(self,ptrs):
        stream=torch.npu.current_stream().npu_stream
        params=(Q*8)(*ptrs,self.overflow.data_ptr())
        args=Args(C.addressof(params),None,C.sizeof(params))
        rc=self.lib.rtKernelLaunchWithHandle(self.handle,Q(0),U(24),C.byref(args),None,P(stream),None)
        if rc:raise RuntimeError(('fan24 launch',rc))

_handles={}
def run(layer,qk,x,g,b,state,slot,indices,lengths,out):
    if not (type(slot) is int and 0<=slot<state.shape[0] and not state.is_contiguous()
            and indices.numel()==1 and indices.dtype==torch.int32 and lengths.shape==(2,)
            and lengths.dtype==torch.int32 and state.shape[1:]==(24,128,128)
            and state.dtype==g.dtype==torch.float32 and out.dtype==b.dtype==qk.dtype==torch.bfloat16
            and g.numel()==b.numel()==24 and qk.shape==(1,16,128)
            and qk.is_contiguous() and x.is_contiguous() and b.is_contiguous() and g.is_contiguous()
            and out.is_contiguous() and state.stride()[1:]==(16384,128,1)
            and state.stride(0)>=393216 and all(t.device==x.device for t in (qk,g,b,state,out,indices,lengths))
            and not torch.npu.is_current_stream_capturing()):
        return False
    s=state.data_ptr()+slot*state.stride(0)*4
    q=qk.data_ptr()
    ptrs=(q,q+2048,x.data_ptr()+4096,g.data_ptr(),b.data_ptr(),s,out.data_ptr())
    if any(not p or p%32 for p in ptrs):return False
    dev=x.device.index
    if dev not in _handles:_handles[dev]=Fan(x.device)
    _handles[dev].launch(ptrs)
    if not getattr(layer,'_grid50_seen',False):
        print(f'GRID50_SITE device={dev} layer={id(layer)} slot={slot}',flush=True)
        layer._grid50_seen=True
    return True
