#include "kernel_operator.h"
using namespace AscendC;
using BF=bfloat16_t;

template <HardEvent E>
__aicore__ inline void fenceTap() {
    auto id=GetTPipePtr()->FetchEventID(E);
    SetFlag<E>(id);
    WaitFlag<E>(id);
}

// Contiguous 3 x 5120 BF16 state page, one valid decode row, four taps.
extern "C" __global__ __aicore__ void sf_t23(GM_ADDR x, GM_ADDR weight, GM_ADDR state, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t D=5120;
    const uint32_t n=D/GetBlockNum();
    const uint32_t col=GetBlockIdx()*n;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 65536);
    auto mem=scratch.Get<float>();
    auto rows=mem.ReinterpretCast<BF>();
    auto fp=mem[4096];
    auto sum=mem[12288], act=mem[13312];
    auto out=mem[14336].ReinterpretCast<BF>();
    GlobalTensor<BF> xg,wg,sg,yg;
    xg.SetGlobalBuffer((__gm__ BF*)x,D);
    wg.SetGlobalBuffer((__gm__ BF*)weight,4*D);
    sg.SetGlobalBuffer((__gm__ BF*)state,3*D);
    yg.SetGlobalBuffer((__gm__ BF*)y,D);
    // Each block owns the same channel interval in all history rows.
    DataCopyParams history{3,static_cast<uint16_t>(n/16),static_cast<uint16_t>((D-n)/16),0};
    DataCopyParams taps{4,static_cast<uint16_t>(n/16),static_cast<uint16_t>((D-n)/16),0};
    DataCopy(rows,sg[col],history);
    DataCopy(rows[3*n],xg[col],n);
    DataCopy(rows[4*n],wg[col],taps);
    fenceTap<HardEvent::MTE2_V>();
    Cast(fp,rows,RoundMode::CAST_NONE,8*n);
    PipeBarrier<PIPE_V>();
    fenceTap<HardEvent::V_MTE3>();
    DataCopyParams shift{3,static_cast<uint16_t>(n/16),0,static_cast<uint16_t>((D-n)/16)};
    DataCopy(sg[col],rows[n],shift);
    Mul(sum,fp,fp[4*n],n);
    PipeBarrier<PIPE_V>();
    MulAddDst(sum,fp[n],fp[5*n],n);
    PipeBarrier<PIPE_V>();
    MulAddDst(sum,fp[2*n],fp[6*n],n);
    PipeBarrier<PIPE_V>();
    MulAddDst(sum,fp[3*n],fp[7*n],n);
    PipeBarrier<PIPE_V>();
    Silu(act,sum,n);
    PipeBarrier<PIPE_V>();
    Cast(out,act,RoundMode::CAST_RINT,n);
    fenceTap<HardEvent::V_MTE3>();
    DataCopy(yg[col],out,n);
}
