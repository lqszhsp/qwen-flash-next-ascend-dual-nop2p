#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;

// A single contiguous host-selected state page. All rows on a core share Q and K.
template <HardEvent E>
__aicore__ inline void SyncFan() {
    auto id = GetTPipePtr()->FetchEventID(E);
    SetFlag<E>(id);
    WaitFlag<E>(id);
}

__aicore__ inline void Dot128(LocalTensor<float> dst, LocalTensor<float> s,
                              LocalTensor<float> x, LocalTensor<float> tmp, uint8_t rows) {
    Mul(tmp, s, x, 64, rows, {1,1,1,16,16,0});
    Mul(tmp[64], s[64], x[64], 64, rows, {1,1,1,16,16,0});
    PipeBarrier<PIPE_V>();
    Add(tmp[64], tmp, tmp[64], 64, rows, {1,1,1,16,16,16});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(dst, tmp[64], 64, rows, 1, 1, 16);
    PipeBarrier<PIPE_V>();
}

// Build in the existing standalone AIV harness; private launch only.
extern "C" __global__ __aicore__ void sf_t23(GM_ADDR query, GM_ADDR key, GM_ADDR value,
                           GM_ADDR decay, GM_ADDR gate, GM_ADDR page, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 139264);
    auto mem = buf.Get<float>();
    auto s = mem[0];
    auto tmp = mem[16384];
    auto q = mem[32768], k = mem[32896], v = mem[33024], d = mem[33152];
    auto gamma = mem[33280], beta = mem[33312];
    auto q16 = mem[33344].ReinterpretCast<BF>();
    auto k16 = mem[33408].ReinterpretCast<BF>();
    auto v16 = mem[33472].ReinterpretCast<BF>();
    auto b16 = mem[33536].ReinterpretCast<BF>();
    auto y16 = mem[33568].ReinterpretCast<BF>();
    GlobalTensor<BF> qg,kg,vg,bg,yg;
    GlobalTensor<float> gg,sg;
    qg.SetGlobalBuffer((__gm__ BF*)query,1024);
    kg.SetGlobalBuffer((__gm__ BF*)key,1024);
    vg.SetGlobalBuffer((__gm__ BF*)value,3072);
    bg.SetGlobalBuffer((__gm__ BF*)gate,24);
    yg.SetGlobalBuffer((__gm__ BF*)output,3072);
    gg.SetGlobalBuffer((__gm__ float*)decay,24);
    sg.SetGlobalBuffer((__gm__ float*)page,393216);
    const uint32_t group = GetBlockIdx()/3, lane = GetBlockIdx()%3;
    const uint32_t row = group*384 + lane*128;
    const uint8_t rows = 128;
    const uint32_t h = row/128;
    const uint32_t first = (128-row%128 < rows) ? 128-row%128 : rows;
    DataCopy(gamma,gg,24);
    DataCopyPad(b16,bg,DataCopyParams{1,48,0,0},DataCopyPadParams{false,0,0,0});
    DataCopy(q16,qg[group*128],128);
    DataCopy(k16,kg[group*128],128);
    DataCopy(v16,vg[row],rows);
    SyncFan<HardEvent::MTE2_V>();
    DataCopy(s,sg[row*128],rows*128);
    Exp(gamma,gamma,24);
    Cast(beta,b16,RoundMode::CAST_NONE,24);
    Cast(q,q16,RoundMode::CAST_NONE,128);
    Cast(k,k16,RoundMode::CAST_NONE,128);
    Cast(v,v16,RoundMode::CAST_NONE,rows);
    PipeBarrier<PIPE_V>();
    Muls(q,q,0.08838834764831845f,128);
    SyncFan<HardEvent::V_S>();
    const float g0=gamma.GetValue(h), b0=beta.GetValue(h);
    const float g1=gamma.GetValue((row+rows-1)/128), b1=beta.GetValue((row+rows-1)/128);
    SyncFan<HardEvent::MTE2_V>();
    Muls(s,s,g0,first*128);
    if(first<rows) Muls(s[first*128],s[first*128],g1,(rows-first)*128);
    PipeBarrier<PIPE_V>();
    Dot128(d,s,k,tmp,rows);
    Sub(d,v,d,rows);
    PipeBarrier<PIPE_V>();
    Muls(d,d,b0,first);
    if(first<rows) Muls(d[first],d[first],b1,rows-first);
    PipeBarrier<PIPE_V>();
    Brcb(tmp,d,rows/8,{1,8});
    PipeBarrier<PIPE_V>();
    // One 8-float block supplies all eight vector blocks of each half row.
    MulAddDst(s,tmp,k,64,rows,{1,0,1,16,1,0});
    MulAddDst(s[64],tmp,k[64],64,rows,{1,0,1,16,1,0});
    PipeBarrier<PIPE_V>();
    SyncFan<HardEvent::V_MTE3>();
    DataCopy(sg[row*128],s,rows*128);
    Dot128(d,s,q,tmp,rows);
    Cast(y16,d,RoundMode::CAST_RINT,rows);
    SyncFan<HardEvent::V_MTE3>();
    DataCopy(yg[row],y16,rows);
}
