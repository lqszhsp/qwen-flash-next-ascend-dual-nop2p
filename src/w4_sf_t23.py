"""Fused rank10 route metadata from an Ascend C kernel; single-token decode, opt-in.

One ``sf_t23`` launch replaces the three device ops that produce the rank10 route metadata:
``torch.topk``, the renormalising division and the ``_sparse_rank10`` Triton kernel. The
returned ``(token_ids, weights, groups)`` triple carries the same bit contract as
``w4_sparse_route.try_metadata``, so everything downstream is the incumbent code path.

Anything unexpected returns ``None`` and the caller runs the incumbent chain unchanged: the
switch is off, the shape/dtype contract is not the one the kernel was built for, or the kernel
could not be registered. Registration is attempted once and never inside graph capture,
because it performs device allocations that must not be captured.
"""
import importlib.util
import json
import os

import torch

ENABLED = os.environ.get('QWEN_W4_SF_T23', '0') == '1'
AUDIT = os.environ.get('QWEN_W4_SF_T23_AUDIT', '0') == '1'
SO_PATH = os.environ.get('QWEN_W4_SF_T23_SO', '/opt/qwen38-runtime/sf_t23/sf_t23_bind.so')

TOPK = 10
LOGITS = 512
GROUP_ROWS = 256
# The embedded device image is pinned by its own header, not by a comment: a rebuilt .so whose
# kernel body changed would otherwise be launched as if it were the validated one.
# [version, type_cnt, aiv_type, aiv_len, aiv_file_len] of the .ascend.kernel.* section, then
# the ELF magic, then sizeof(Args) of the launch struct.
# blob_probe() hands back uint32 words, so every word here is the little-endian reading of the
# bytes on disk: the magic is \x7f 'E' 'L' 'F' = 0x464C457F, NOT 0x7F454C46. Writing the literal
# in big-endian order makes the guard refuse the one kernel that passed the device window, and
# the module then disables itself permanently at startup (seen live 2026-10-18: two "disabled"
# lines with blob:[1,1,1,5592,5592,1179403647,48] and no "armed" line). Derived from the byte
# literal instead of spelled out so it cannot be re-broken by a reader.
PAD_FOLD = os.environ.get('QWEN_MOE_PAD_FOLD','0') == '1'
BLOB_HEAD = (1, 1, 1, 5592, 5592)
if PAD_FOLD:
    SO_PATH = '/opt/qwen38-runtime/sf_t23_fold/sf_t23_bind.so'
    BLOB_HEAD = (1, 1, 1, 5896, 5896)
ELF_MAGIC = int.from_bytes(b"\x7fELF", "little")
ARGS_SIZE = 48
AUDIT_EVERY = 2000
# A decode step reaches this hook once per MoE layer, so one whole step is LAYERS fused launches.
# The count is audited at exactly this value too: production captures the decode shape into a
# piecewise cudagraph, and replay does not run Python, so the counter freezes shortly after start-up.
# Without a line at a count that a reader outside the process can see, "armed and captured the
# fused launch into the graph" and "armed after the graph was captured" are the same observation.
LAYERS = 48

_STATE = {'bind': None, 'ready': False, 'disabled': False, 'reason': '', 'blob': None,
          'stream_attr': ''}
_COUNTS = {'fused': 0, 'fallback': 0}


def _emit(event, **fields):
    if not AUDIT:
        return
    # stdout, not logging: the vllm logger attaches to a namespace with propagate=False, so
    # whether an INFO line survives depends on import order and cannot be proven from outside.
    # pid because both TP workers share one container log and the counters are per-process.
    print('SF_T23 ' + json.dumps({'event': event, 'pid': os.getpid(), **fields},
                                 sort_keys=True), flush=True)


def _disable(reason):
    _STATE['disabled'] = True
    _STATE['ready'] = False
    _STATE['reason'] = reason
    _emit('disabled', reason=reason, so=SO_PATH)


def _fallback(reason):
    _COUNTS['fallback'] += 1
    if _COUNTS['fallback'] == 1:
        _emit('fallback', reason=reason)
    return None


def _stream_handle():
    current = torch.npu.current_stream()
    attrs = (_STATE['stream_attr'],) if _STATE['stream_attr'] else ('npu_stream', 'cuda_stream',
                                                                    'stream')
    for attr in attrs:
        value = getattr(current, attr, None)
        if callable(value):
            try:
                _STATE['stream_attr'] = attr
                return int(value()), attr
            except TypeError:
                continue
        elif isinstance(value, int):
            _STATE['stream_attr'] = attr
            return value, attr
    raise RuntimeError('no npu stream handle')


def _arm():
    """Load the bind module and register the kernel; False while the kernel is unusable."""
    if _STATE['ready']:
        return True
    if _STATE['disabled']:
        return False
    if _STATE['bind'] is None:
        if not os.path.exists(SO_PATH):
            _disable('so_missing')
            return False
        try:
            spec = importlib.util.spec_from_file_location('sf_t23_bind', SO_PATH)
            bind = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(bind)
        except Exception as exc:
            _disable('import:%s' % type(exc).__name__)
            return False
        blob = list(bind.blob_probe())
        if len(blob) != 7 or tuple(blob[:5]) != BLOB_HEAD or blob[5] != ELF_MAGIC \
                or blob[6] != ARGS_SIZE:
            _disable('blob:%s' % blob)
            return False
        if not bind.check_soc():
            _disable('soc_version')
            return False
        _STATE['bind'] = bind
        _STATE['blob'] = blob
    if torch.npu.is_current_stream_capturing():
        # Registration allocates device memory, so never do it inside a capture. This step
        # runs the incumbent chain; a later eager step arms the kernel.
        return False
    if not _STATE['bind'].init_direct():
        _disable('register:%s' % _STATE['bind'].diag())
        return False
    _STATE['ready'] = True
    _emit('armed', ready=True, reason='', so=SO_PATH, blob=_STATE['blob'],
          capturing=bool(torch.npu.is_current_stream_capturing()))
    return True


def _eligible(module, hidden_states, router_logits, top_k, renormalize):
    return (renormalize
            and top_k == TOPK
            and module.upstream_route == 'rank10'
            and int(module.local_count) == GROUP_ROWS
            and int(module.expert_start) in (0, GROUP_ROWS)
            and hidden_states.dim() == 2 and int(hidden_states.shape[0]) == 1
            and router_logits.dim() == 2
            and int(router_logits.shape[0]) == 1 and int(router_logits.shape[1]) == LOGITS
            and hidden_states.device.type == 'npu'
            and router_logits.device == hidden_states.device
            and router_logits.is_contiguous())


def try_fused(module, hidden_states, router_logits, top_k, renormalize):
    """Return ``(token_ids, weights, groups)`` from one kernel, or ``None`` to fall back."""
    if not ENABLED or _STATE['disabled']:
        return None
    if not _eligible(module, hidden_states, router_logits, top_k, renormalize):
        # Not a candidate shape at all (prefill, another route, another topology). That is
        # not a fallback; counting it would hide the fallbacks that matter.
        return None
    if not _arm():
        return _fallback('not_ready')
    bind = _STATE['bind']
    if PAD_FOLD and (router_logits.dtype != torch.bfloat16 or router_logits.data_ptr() % 32):
        return _fallback('seq45_contract')
    probs = router_logits if PAD_FOLD else torch.softmax(router_logits.float(), dim=-1)
    expected = torch.bfloat16 if PAD_FOLD else torch.float32
    if probs.dtype != expected or not probs.is_contiguous():
        return _fallback('probs_layout')
    token_ids = torch.empty(TOPK, device=probs.device, dtype=torch.int64)
    weights = torch.empty(TOPK, device=probs.device, dtype=torch.float32)
    groups = torch.empty((GROUP_ROWS, 2), device=probs.device, dtype=torch.int64)
    try:
        stream, _ = _stream_handle()
        ret = bind.launch_direct(probs.data_ptr(), token_ids.data_ptr(), weights.data_ptr(),
                                 groups.data_ptr(), int(module.expert_start), 1, stream)
    except Exception as exc:
        _disable('launch:%s' % type(exc).__name__)
        return None
    if ret != 0:
        # A non-zero return means the launch contract broke; do not retry it per layer.
        _disable('launch_ret:%d' % ret)
        return None
    _COUNTS['fused'] += 1
    if PAD_FOLD and _COUNTS['fused'] <= LAYERS:
        print(f"SEQ45 rank={int(module.expert_start)//256} call={_COUNTS['fused']} bf16=1",flush=True)
    if AUDIT and (_COUNTS['fused'] == 1 or _COUNTS['fused'] == LAYERS
                  or _COUNTS['fused'] % AUDIT_EVERY == 0):
        _emit('route', rank=int(getattr(module, 'tp_rank', -1)),
              layer=int(getattr(module, 'layer_idx', -1)),
              expert_start=int(module.expert_start), fused_calls=_COUNTS['fused'],
              fallback=_COUNTS['fallback'],
              capturing=bool(torch.npu.is_current_stream_capturing()))
    return token_ids, weights, groups


def snapshot():
    """Arm identity, for the CPU-side gates and for any later in-process parity probe."""
    return {'enabled': ENABLED, 'audit': AUDIT, 'so': SO_PATH, 'blob': _STATE['blob'],
            'ready': _STATE['ready'], 'disabled': _STATE['disabled'],
            'reason': _STATE['reason'],
            'fused': _COUNTS['fused'], 'fallback': _COUNTS['fallback']}
