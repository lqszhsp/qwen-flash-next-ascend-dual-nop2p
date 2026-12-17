"""Tap50: one contiguous page per non-speculative TP2 decode. Keep runtime objects alive."""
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

HASH='6e27d2e05eaa6e9524123d1eb7d2081d0e1c5806e0d454f4ac57d43190e4493d'
class Tap:
    def __init__(self, device):
        obj=Path('/opt/tap50/tap.o').read_bytes()
        assert hashlib.sha256(obj).hexdigest()==HASH and C.sizeof(Args)==40
        self.blob=C.create_string_buffer(obj)
        self.desc=Binary(0x41415246,0,C.addressof(self.blob),len(obj))
        self.handle=P()
        self.lib=C.CDLL('libruntime.so')
        self.overflow=torch.zeros(64,device=device,dtype=torch.uint8)
        rc=self.lib.rtRegisterAllKernel(C.byref(self.desc),C.byref(self.handle))
        if rc or not self.handle.value:raise RuntimeError(('tap registration',rc))
    def launch(self,ptrs):
        stream=torch.npu.current_stream().npu_stream
        params=(Q*5)(*ptrs,self.overflow.data_ptr())
        args=Args(C.addressof(params),None,C.sizeof(params))
        rc=self.lib.rtKernelLaunchWithHandle(self.handle,Q(0),U(5),C.byref(args),None,P(stream),None)
        if rc:raise RuntimeError(('tap launch',rc))

_handles={}
def apply_tap(layer,x,w,state,slot,indices,lengths,out):
    # Only called inside the one-token TP2 decode dispatch. Match _single_state.
    if not (type(slot) is int and 0<=slot<state.shape[0] and not state.is_contiguous()
            and layer.conv1d.bias is None and layer.activation
            and indices is not None and indices.numel()==1 and indices.dtype==torch.int32
            and lengths is not None and lengths.shape==(2,) and lengths.dtype==torch.int32
            and state.shape[1:]==(3,5120) and state.stride()[1:]==(5120,1)
            and state.stride(0)>=15360 and x.shape==out.shape==(1,5120) and w.shape==(4,5120)
            and state.dtype==x.dtype==w.dtype==out.dtype==torch.bfloat16
            and x.is_contiguous() and w.is_contiguous() and out.is_contiguous()
            and all(t.device==x.device for t in (state,w,out,indices,lengths))
            and not torch.npu.is_current_stream_capturing()):
        return False
    s=state.data_ptr()+slot*state.stride(0)*2
    ptrs=(x.data_ptr(),w.data_ptr(),s,out.data_ptr())
    if any(not p or p%32 for p in ptrs):return False
    dev=x.device.index
    if dev not in _handles:_handles[dev]=Tap(x.device)
    _handles[dev].launch(ptrs)
    if not getattr(layer,'_tap50_seen',False):
        print(f'TAP50_SITE device={dev} layer={id(layer)} slot={slot} cores=5',flush=True)
        layer._tap50_seen=True
    return True
