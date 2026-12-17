"""Decode-only TGR adapters, confined to candidate images."""
import logging
import torch
import triton
import triton.language as tl
from cann_ops_transformer_custom.ops.mhc.text_gated_residual.text_gated_residual import text_gated_residual

@triton.jit
def _combine(H, X, G, Y, D:tl.constexpr, BLOCK:tl.constexpr):
    branch=tl.program_id(0)
    d=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    g=tl.load(G+branch).to(tl.float32)
    x=tl.load(X+d,d<D,0).to(tl.float32)
    h=tl.load(H+branch*D+d,d<D,0).to(tl.float32)
    product=(x*g).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+branch*D+d,h+product,d<D)

def combine(hidden,block,ready):
    out=torch.empty_like(hidden)
    _combine[(4,triton.cdiv(block.numel(),512))](hidden,block,ready,out,D=block.numel(),BLOCK=512,enable_fp_fusion=False)
    return out

def enabled(x,dim):
    return (x.device.type=='npu' and x.dtype==torch.bfloat16 and x.numel()==dim
            and x.shape[-1]==dim and x.is_contiguous())

# Detached single-token kernel. Allocate scratch separately from the returned state:
# a residual can remain live across a graph boundary, the scratch never escapes.
from pathlib import Path
import os
from fuse50_private import Kernel, TILING, WORK, FUSED, sha

_fuse_context = {}
_fuse_seen = set()
# Scratch does not escape the launch. Serial submissions on one stream share it.
# The tensor owner stays live for the worker lifetime, including graph replay.
_scratch_by_stream = {}

def _scratch(device,stream):
    key=(device.index,stream.npu_stream)
    cached=_scratch_by_stream.get(key)
    if cached is None:
        buf=torch.empty(WORK,device=device,dtype=torch.uint8)
        cached=(stream,buf)
        _scratch_by_stream[key]=cached
        print(f'POOL50_SLOT device={device.index} pid={os.getpid()} slot={len(_scratch_by_stream)} bytes={WORK}',flush=True)
    return cached[1]

def _prepare(device):
    if device in _fuse_context:
        return _fuse_context[device]
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError('Fuse50 must register before graph capture')
    assert device.index == torch.npu.current_device() and device.index in (0,1)
    kernel = Kernel(Path('/opt/fuse50/candidate.o'))
    td = torch.tensor(list(TILING), dtype=torch.uint8, device=device)
    assert bytes(td.cpu().tolist()) == TILING
    _fuse_context[device] = (kernel,td)
    print(f'FUSE50_READY device={device.index} pid={os.getpid()} obj={FUSED}',flush=True)
    return kernel,td

def _eligible(self,hidden,block,gate):
    return (self.use_combine and self.hc_count==4 and self.lora_rank==320 and self.hidden_size==2560
            and block is not None and gate is not None and tuple(hidden.shape)==(1,10240)
            and tuple(block.shape)==(1,2560) and tuple(gate.shape)==(1,4)
            and enabled(hidden,10240) and enabled(block,2560) and enabled(gate,4)
            and hidden.device==block.device==gate.device and not torch.is_grad_enabled())

def _fused(self,hidden,block,gate):
    device=hidden.device
    assert device.index==torch.npu.current_device()
    kernel,td=_prepare(device)
    wd,wu,wg,gamma=self._tgr_weights
    out=torch.empty(10240+2560+4,device=device,dtype=torch.bfloat16)
    y=out[:10240].view(1,1,10240)
    m=out[10240:12800].view(1,1,2560)
    z=out[12800:].view(1,1,4)
    stream=torch.npu.current_stream()
    scratch=_scratch(device,stream)
    parts=(hidden.view(1,1,10240),wd,wu,wg,gamma,m,z,block,gate,y,scratch,td)
    kernel.launch(parts,stream.npu_stream)
    mode=int(torch.npu.is_current_stream_capturing())
    key=(device.index,mode,id(self))
    if key not in _fuse_seen:
        _fuse_seen.add(key)
        print(f'FUSE50_SITE device={device.index} pid={os.getpid()} capture={mode} site={id(self)}',flush=True)
    return y.view(1,10240),m.view(1,2560),z.view(1,4)

def install_qwen38(cls):
    old_mix,old_combined,old_combine=cls._eager_mix,cls._eager_combine_and_mix,cls.combine
    def mix(self,x):
        if not enabled(x,10240) or not self.use_combine:return old_mix(self,x)
        weights(self)
        wd,wu,wg,gamma=self._tgr_weights
        mixed,ready=text_gated_residual(x.view(1,1,10240),wd,wu,wg,4,gamma)
        return x,mixed.view(1,2560),ready.view(1,4)
    def weights(self):
        if not hasattr(self,'_tgr_weights'):
            w=self.input_mix_weight_down_block_inject.weight
            self._tgr_weights=(w[:self.lora_rank].contiguous(),self.input_mix_weight_up.weight.contiguous(),
                w[self.lora_rank:self.lora_rank+self.hc_count].contiguous(),self.hc_norm.weight.float().contiguous())
            logging.getLogger(__name__).warning('TGR_DECODE_ACTIVE dim=10240 rank=320 processed-inject=1')
    def post(self,hidden,block,injection):
        if enabled(hidden,10240) and injection is not None:return combine(hidden,block,injection)
        return old_combine(self,hidden,block,injection)
    def combined(self,hidden,block,injection):
        if hidden.device.type=='npu' and self.use_combine and hidden.device not in _fuse_context:
            _prepare(hidden.device)
        if _eligible(self,hidden,block,injection):
            weights(self)
            return _fused(self,hidden,block,injection)
        if not enabled(hidden,10240):return old_combined(self,hidden,block,injection)
        return mix(self,post(self,hidden,block,injection))
    cls._eager_mix,cls._eager_combine_and_mix,cls.combine=mix,combined,post

def install_qwen4(cls):
    old=cls.forward
    def forward(self,x):
        if not enabled(x,8192) or self.block_inject_weight is None:return old(self,x)
        if not hasattr(self,'_tgr_weights'):
            self._tgr_weights=(self.input_mix_weight_down.weight.contiguous(),self.input_mix_weight_up.weight.contiguous(),
                self.block_inject_weight.weight.contiguous(),self.hc_norm.weight.float().contiguous())
            logging.getLogger(__name__).warning('TGR_DECODE_ACTIVE dim=8192 rank=256 processed-inject=1')
        wd,wu,wg,gamma=self._tgr_weights
        mixed,ready=text_gated_residual(x,wd,wu,wg,4,gamma)
        return mixed,x,ready
    cls.forward=forward
