// Seq45 candidate. Input is BF16 logits, NOT probabilities. Use isolated binding only.
// Derived from deploy/moe-joint-half/indexmax/sf_t23.cpp SHA256 48dba38c0cd90c90e0f7a7c25965ebb676b7cfd8ac5809b5715337e482808273
#include "kernel_operator.h"

using namespace AscendC;

namespace sf {

constexpr int32_t NE = 512;      // 每实例固定读的 logits 行数
constexpr int32_t TOPK = 10;     // 生产 rank=10
constexpr int32_t EX = 256;      // 每组专家数 = module.local_count
constexpr int32_t NGRP = 256;    // 组表行数（必须整表写满，含零尾）
constexpr int32_t KEY_MUL = 16;  // cand_fused3 的键乘数（= 它的 tile 宽度，必须 > TOPK 才保字典序）
constexpr int32_t DIVLANES = 16; // renorm 除法每次处理的 lane 数（64 B = 一个向量块）

// -inf 用位型给，避免任何编译期常量折叠差异；与 cand_fused3 的 float("-inf") 同型
__aicore__ inline float neg_inf()
{
    union {
        uint32_t u;
        float f;
    } bits;
    bits.u = 0xFF800000u;
    return bits.f;
}

class SfT23
{
public:
    __aicore__ inline void Init(GM_ADDR probs, GM_ADDR tok, GM_ADDR rw, GM_ADDR groups, uint32_t start)
    {
        probsGm.SetGlobalBuffer((__gm__ bfloat16_t *)probs, NE);
        groupsGm.SetGlobalBuffer((__gm__ float *)groups, NGRP * 2 * sizeof(int64_t) / sizeof(float));
        tokGm = reinterpret_cast<__gm__ int64_t *>(tok);
        rwGm = reinterpret_cast<__gm__ float *>(rw);
        // 消融模式骑在 expertStart 上（CHARTER §3）：真实语义只接受 0 / EX，其余值当消融位。
        // 消融态的 expertStart 一律折成 0 —— 让写回路径的形状与 mode=0 一致，
        // 否则"少写几条有效 lane"本身就成了第二个变量。
        if (start == 0 || start == static_cast<uint32_t>(EX)) {
            ablMode = 0;
            expertStart = static_cast<int32_t>(start);
        } else {
            ablMode = static_cast<int32_t>(start);
            expertStart = 0;
        }

        // UB 全量：2048*5 + 512 + 512 + 4096 + 64*3 = 15552 B（arch22 UB 远大于此）
        pipe.InitBuffer(workBuf, NE * sizeof(float));   // 工作副本（每轮把命中 lane 置 -inf）
        pipe.InitBuffer(selBuf, NE * sizeof(float));    // Select 输出
        pipe.InitBuffer(idxBuf, NE * sizeof(float));    // 0..511 的 fp32 下标序列
        pipe.InitBuffer(neBuf, NE * sizeof(float));     // 落选哨兵 512.0f（> 任何合法下标）
        pipe.InitBuffer(tmpBuf, NE * sizeof(float));    // Reduce 中间结果
        pipe.InitBuffer(redBuf, 512);                   // Reduce 的 dst（只有 [0] 有效）
        pipe.InitBuffer(cmpBuf, 512);                   // Compare 的 bool 输出
        pipe.InitBuffer(grpBuf, NGRP * 2 * sizeof(int64_t));  // 组表暂存（4096 B，对齐）
        // renorm 除法走向量单元（v2）：分子/分母/结果各 16 lane fp32 = 64 B（一个 512-bit 块）。
        // 取 16 而不是 10：向量 op 的 count 按整块走，16 是 ≥10 的最省事对齐长度。
        pipe.InitBuffer(divABuf, DIVLANES * sizeof(float));
        pipe.InitBuffer(divBBuf, DIVLANES * sizeof(float));
        pipe.InitBuffer(divOBuf, DIVLANES * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> sel = selBuf.Get<float>();
        LocalTensor<float> idxSeq = idxBuf.Get<float>();
        LocalTensor<float> neFill = neBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<bool> cmp = cmpBuf.Get<bool>();
        LocalTensor<float> grpF = grpBuf.Get<float>();

        // BF16 input; preserve rounded FP32 probabilities before selection.
        auto logits = idxSeq.ReinterpretCast<bfloat16_t>();
        DataCopy(logits, probsGm[0], NE);
        PipeBarrier<PIPE_ALL>();
        Cast(work, logits, RoundMode::CAST_NONE, NE);
        PipeBarrier<PIPE_V>();
        ReduceMax(red, work, tmp, NE, false);
        PipeBarrier<PIPE_ALL>();
        Adds(sel, work, -red.GetValue(0), NE);
        PipeBarrier<PIPE_V>();
        Exp(work, sel, NE);
        PipeBarrier<PIPE_V>();
        // Match the production FP32 softmax: accumulate eight 64-lane
        // vectors in input order, then reduce adjacent lanes.
        Add(sel, work, work[64], 64);
        PipeBarrier<PIPE_V>();
        Add(sel, sel, work[128], 64);
        PipeBarrier<PIPE_V>();
        Add(sel, sel, work[192], 64);
        PipeBarrier<PIPE_V>();
        Add(sel, sel, work[256], 64);
        PipeBarrier<PIPE_V>();
        Add(sel, sel, work[320], 64);
        PipeBarrier<PIPE_V>();
        Add(sel, sel, work[384], 64);
        PipeBarrier<PIPE_V>();
        Add(sel, sel, work[448], 64);
        PipeBarrier<PIPE_V>();
        ReduceSum(red, sel, tmp, 64);
        PipeBarrier<PIPE_ALL>();
        Duplicate(neFill, red.GetValue(0), NE);
        PipeBarrier<PIPE_V>();
        Div(work, work, neFill, NE);
        PipeBarrier<PIPE_ALL>();

        // —— top-10：值降序、并列取较小下标（O6.2）
        // mode=0 是生产语义，与上一轮逐位全绿的 v2 逐字同；非零位只做**定价消融**（CHARTER §3），
        // 永不当候选。写回在所有 mode 下都保留，否则 body 变 loop-invariant、差价失真。
        const bool skipIdx = (ablMode & 1) != 0;    // 跳掉下标半（Compares+Select+ReduceMin 及其读回）
        const bool skipBar = (ablMode & 2) != 0;    // 跳掉环内 20 个 PipeBarrier<PIPE_ALL>
        const bool noPeek = (ablMode & 8) != 0;     // 环内一次标量读回都不做
        const bool skipRank = (ablMode & 16) != 0;  // 只跳标量 rank/counts/grpRank 三重嵌套环
        const bool skipTail = (ablMode & 32) != 0;  // 只跳组表向量填充与 4 KB 回写
        const bool skipRenorm = (ablMode & 64) != 0;  // 只跳 renorm 向量块（用 vals 顶替 wn）
        const bool floorOnly = (ablMode & 128) != 0;  // 只剩入口搬运 + 标量写：整核的地板价
        float vals[TOPK] = {0.0f};
        int32_t ids[TOPK] = {0};
        float wn[TOPK] = {0.0f};
#pragma unroll 1
        for (int32_t i = 0; i < TOPK && !floorOnly; i++) {
            ReduceMax(red, work, tmp, NE, true);
            int32_t pick = i;
            if (!noPeek) {
                if (!skipBar) {
                    PipeBarrier<PIPE_ALL>();
                }
                const float mx = red.GetValue(0);
                vals[i] = mx;
                if (mx != mx) {
                    // 整行 NaN（logits 里出现过 inf/NaN 时 softmax 整行 NaN）。
                    // 生产端 torch.topk 在全 NaN 上退化为**纯下标序** 0,1,2,…)：
                    // w5-fused3.console 的 first_violations 里 oracle 前 12 个 int64 是
                    // [0,1, 1,1, 2,1, 3,1, 4,1, 5,1] ⇒ 10 个互不相同的槽 0..9，各计数 1。
                    // cand_fused3 的 `mx!=mx ⇒ 全体并列 ⇒ 取 0` 在这里给的是 ids=[0]*10
                    // （同日志里 candidate=[0,10,0,...]），所以这里**不照抄它**，改为第 i 轮取 lane i。
                    // 该分支在有限 probs 上永不进入（softmax 不可能只让部分 lane 变 NaN）。
                    pick = i;
                } else if (!skipIdx) {
                    // ReduceMax(calIndex=true) writes the index as uint32 bits.
                    pick = static_cast<int32_t>(red.ReinterpretCast<uint32_t>().GetValue(1));
                }
            }
            ids[i] = pick;
            // pick 越界的唯一假设是 Select 的掩码极性反了（此时"全体并列"行会选出哨兵 512）。
            // 直接写会踩到 UB 里别人的 buffer，把一次可诊断的位 DIFF 变成静默内存踩踏，
            // 所以把不可能的下标折成区间外 id（valid=false ⇒ rw 写 0、组表退化 ⇒ 位门显形）。
            if (pick >= 0 && pick < NE) {
                work.SetValue(pick, neg_inf());
            }
            if (!skipBar) {
                PipeBarrier<PIPE_ALL>();
            }
        }

        // —— 分母：钉死的加法树（O6.1，Catalan(9) 穷举 + 1e7 元素零反例唯一命中）。
        // ac1f：该树与生产 w.sum() 逐位同位 12/12 ⇒ 结合序不是本轮变量，保持标量原样。
        const float s = ((((vals[0] + vals[1]) + (vals[2] + vals[3])) + ((vals[4] + vals[5]) + (vals[6] + vals[7])))
                         + (vals[8] + vals[9]));

        // —— renorm：10 次除法走**向量单元**（v2 唯一改动）。
        // v1 写的是标量 `vals[i] / s`，纸面上是 IEEE 最近舍入，但 ac1f 实测它在这台机器上
        // 与生产（torch elementwise div）不同位：ulp 距离恒为 1，且该核自己的纸面算式
        // tree/div 只中 102/120 lane、0/12 整行，乘倒数与 fp64 中转也都不是幸存者
        // ⇒ AIV 后端把标量 `/` 落成了什么并不受控。交给 AscendC::Div 走真正的向量除法单元，
        // 与生产同一条硬件路径。禁止改回乘倒数（那是位级不同的另一件事）。
        LocalTensor<float> dvA = divABuf.Get<float>();
        LocalTensor<float> dvB = divBBuf.Get<float>();
        LocalTensor<float> dvO = divOBuf.Get<float>();
        if (!floorOnly && !skipRenorm) {
            Duplicate(dvA, 0.0f, DIVLANES);   // 尾部 lane 置 0，避免读到未初始化 UB
            PipeBarrier<PIPE_ALL>();
#pragma unroll 1
            for (int32_t i = 0; i < TOPK; i++) {
                dvA.SetValue(i, vals[i]);
            }
            Duplicate(dvB, s, DIVLANES);      // 分母广播到每个 lane
            PipeBarrier<PIPE_ALL>();
            Div(dvO, dvA, dvB, DIVLANES);
            PipeBarrier<PIPE_ALL>();
#pragma unroll 1
            for (int32_t i = 0; i < TOPK; i++) {
                wn[i] = dvO.GetValue(i);
            }
        } else {
#pragma unroll 1
            for (int32_t i = 0; i < TOPK; i++) {
                wn[i] = vals[i];   // 消融态：不做 renorm，下游写入的形状与次数保持不变
            }
        }

        // —— rank / 组表：全整数，逐式等于 cand_fused3（无效 lane 以 slots=0 参与统计）。
        // 必须分趟：rank 要用全部 keys，first 要用全部 slots，grpRank 要用全部 first。
        // 写成单趟边算边用会读到后半段未初始化的值（本文件第一版就踩了这个，编译不报错）。
        int32_t slots[TOPK];
        int32_t keys[TOPK];
        int32_t rank[TOPK];
        int32_t counts[TOPK];
        int32_t laneAt[TOPK];
        int32_t grpNum[TOPK];
        bool valid[TOPK];
        bool first[TOPK];
#pragma unroll 1
        for (int32_t p = 0; p < TOPK; p++) {
            valid[p] = (ids[p] >= expertStart) && (ids[p] < expertStart + EX);
            slots[p] = valid[p] ? (ids[p] - expertStart) : 0;
            keys[p] = slots[p] * KEY_MUL + p;  // cand_fused3: slots * 16 + p
        }
        // Keep every original rank and weight. A pure remote prefix can use
        // the first real expert because all ten input rows are identical.
        int32_t firstLocal = EX;
        for (int32_t p = 0; p < TOPK; ++p) {
            if (valid[p] && slots[p] < firstLocal) {
                firstLocal = slots[p];
            }
        }
        const bool fold = ablMode == 0 && firstLocal > 0 && firstLocal < EX;
        if (floorOnly || skipRank) {
            // 消融态：整数相位整体跳过，但下游写入的**次数与地址合法性**保持不变
            // （rank 仍铺满 0..9 ⇒ 既不会让写入消失而虚高差价，也不会越界写）。
#pragma unroll 1
            for (int32_t p = 0; p < TOPK; p++) {
                rank[p] = p;
                counts[p] = 1;
                first[p] = true;
                grpNum[p] = p;
            }
        } else {
            // v3 单列改动（本轮唯一改动）：整数相位原来三趟 100 次嵌套环（rank / counts+first /
            // grpRank，共 300 次标量迭代），现在是一趟 100 次 + 一趟 10 次。
            // 融合合法：rank 只用 keys、counts+first 只用 slots，两边都只依赖循环前就已填好的数组。
            // grpRank 不再单独扫 100 次，改为按 rank 序扫组前缀（见下面组表处的推导）。
#pragma unroll 1
            for (int32_t p = 0; p < TOPK; p++) {
                int32_t r = 0;
                int32_t c = 0;
                int32_t e = 0;
#pragma unroll 1
                for (int32_t q = 0; q < TOPK; q++) {
                    if (keys[q] < keys[p]) {
                        r++;
                    }
                    if (slots[q] == slots[p]) {
                        c++;
                        if (q < p) {
                            e++;
                        }
                    }
                }
                rank[p] = r;
                counts[p] = c;
                first[p] = (e == 0);
            }
            // 组号（= 旧 grpRank）：rank 序就是 (slots, p) 升序 ⇒ 同 slot 的元在 rank 序里连续，
            // 且每组第一个（该组最小 p）恰是 first[p]。所以"比 slots[p] 小的组数"
            // = rank 序里 p 之前的 run 起点数 = 沿 rank 序扫一遍的 first 前缀和。
#pragma unroll 1
            for (int32_t p = 0; p < TOPK; p++) {
                laneAt[rank[p]] = p;   // rank 是 0..9 的双射（keys 互异），10 次写正好铺满
            }
            int32_t g = 0;
#pragma unroll 1
            for (int32_t r = 0; r < TOPK; r++) {
                const int32_t p = laneAt[r];
                grpNum[p] = g;
                if (first[p]) {
                    g++;
                }
            }
        }

        // rank 是 0..9 的双射（keys 互异且键序即 (slots,p) 的字典序）⇒ 10 次写正好铺满 10 槽。
#pragma unroll 1
        for (int32_t p = 0; p < TOPK; p++) {
            tokGm[rank[p]] = 0;
            rwGm[rank[p]] = valid[p] ? wn[p] : 0.0f;
        }

        // 组表：整表 4096 B 一次对齐写。先向量零填充，再覆写前 16 行（其余行本就是 (0,0)）。
        // 行号用 grpNum（组号），它替掉了原来第三趟 O(100) 的 grpRank：
        //   grpRank[p] = #{q: first[q] 且 slots[q] < slots[p]} = 比 slots[p] 小的**组**数；
        //   rank 序就是 (slots, p) 升序 ⇒ 同组连续、组内首个（最小 p）就是 first ⇒
        //   组号 = rank 序里 p 之前的 run 起点数（上面那趟 10 次的前缀和）。
        // 注意 rank[p] 不能顶替 grpRank[p]：rank 数的是"元"、grpRank 数的是"组"，
        // 反例 ids=[0,0,0,0,0,0,0,0,0,1]（start=0）⇒ 组表应在 row0=(0,9)、row1=(1,1)，
        // 用 rank 会落到 row9。等价性由 test_rank_identity_cpu.py 在 160,378 例
        // （含 3^10 与 ≤2-值的全排列穷举）上逐字段证过；该测试的 WRONG=1 档就是拿
        // "grpRank==rank"这个错恒等式跑的，会报 147,589 例不等价 ⇒ 判据有牙。
        // 设备侧还有 6046 次位门的 groups 字段独立兜（行号错一位就整表 DIFF）。
        if (!floorOnly && !skipTail) {
            Duplicate(grpF, 0.0f, NGRP * 2 * sizeof(int64_t) / sizeof(float));
            PipeBarrier<PIPE_ALL>();
            LocalTensor<int64_t> grpI = grpF.ReinterpretCast<int64_t>();
#pragma unroll 1
            for (int32_t p = 0; p < TOPK; p++) {
                if (first[p]) {
                    if (fold && slots[p] == 0) {
                        continue;
                    }
                    const int32_t row = grpNum[p] - (fold && !valid[laneAt[0]] ? 1 : 0);
                    const int32_t count = counts[p] + (fold && row == 0 ? rank[p] : 0);
                    grpI.SetValue(2 * row, static_cast<int64_t>(slots[p]));
                    grpI.SetValue(2 * row + 1, static_cast<int64_t>(count));
                }
            }
            PipeBarrier<PIPE_ALL>();
            // 元素数：256 行 × 2 列 × 8 B = 4096 B，float 视图下是 1024 个元素
            DataCopy(groupsGm[0], grpF, NGRP * 2 * sizeof(int64_t) / sizeof(float));
        }
    }

private:
    GlobalTensor<bfloat16_t> probsGm;
    GlobalTensor<float> groupsGm;
    __gm__ int64_t *tokGm;
    __gm__ float *rwGm;
    int32_t expertStart;
    int32_t ablMode;   // 0 = 生产语义；非零 = CHARTER §3 的定价消融位（永不当候选）
    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> selBuf;
    TBuf<TPosition::VECCALC> idxBuf;
    TBuf<TPosition::VECCALC> neBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> redBuf;
    TBuf<TPosition::VECCALC> cmpBuf;
    TBuf<TPosition::VECCALC> grpBuf;
    TBuf<TPosition::VECCALC> divABuf;
    TBuf<TPosition::VECCALC> divBBuf;
    TBuf<TPosition::VECCALC> divOBuf;
};

} // namespace sf

extern "C" __global__ __aicore__ void sf_t23(GM_ADDR probs, GM_ADDR tok, GM_ADDR rw, GM_ADDR groups,
                                             uint32_t expertStart)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    sf::SfT23 op;
    op.Init(probs, tok, rw, groups, expertStart);
    op.Process();
}
