### Misc discussion on performance

有朋友也在普通主板上用两张昇腾卡跑 MoE，卡间没有 P2P、需要经主机中转吗？我在 2×910B4-1、PCIe 5.0 x8/x8 上跑了一个定制 vLLM Ascend 版本，想找相似配置的用户对照数据。其他卡型、不同模型或没有提速的实验也欢迎。

I'm looking for comparable measurements from dual Ascend systems without direct device-to-device transfers. In particular, how do you separate rank arrival skew from host-staged collective latency? This is a custom runtime experience report, not a regression report against stock vLLM Ascend.

### Proposal to improve performance

For single-request decode, we use a stream-ordered host callback for small TP2 reductions, keep local experts resident, and overlap GDN gate computation and output clearing with the main projection. In an earlier eight-step trace, the rank that computed less tended to wait longer at MoE joins (opposite compute/wait deltas in 375 of 384 pairs). This is one reason I would like to compare **arrival skew and transfer time separately**.

| Prompt tokens | TTFT | Prefill tok/s | Previous local build | Current decode tok/s |
|---:|---:|---:|---:|---:|
|16,198|7.432 s|2,184.62|43.465|48.372|
|32,383|15.170 s|2,139.48|43.327|48.279|

One active request, 128 output tokens, fresh cache salt, one warmup then median of three runs per length. Separate production windows, several changes combined. No P2P control. [Source, synthetic benchmark and anonymized results](https://github.com/lqszhsp/qwen-flash-next-ascend-dual-nop2p).

尤其想请教三个问题：

1. 每步 96 次小归约，每次每卡单向约 5 KiB。你们怎样拆分主机中转时间和等另一张卡的时间？有没有同类消息的 P50/P95？
2. 专家分配不均时，调整专家放置、绑核或 NUMA 亲和性，哪一项对单请求解码帮助最大？有没有对长输入首字时间的副作用？
3. 有人在 PCIe 交换芯片下试过四卡、依然没有 P2P 吗？希望了解单请求实测和同步开销。

### Your current environment

- 2× Ascend 910B4-1, 32 GT/s ×8 per card, i7-14700KF / Z790 / 192 GiB RAM. Host staging via custom runtime, direct PCIe and RoCE paths disabled.
- Qwen3.8-Flash-Next W4A16, TP2, 256 local experts per rank, 262144 max context, chunked prefill 2048.
- Modified vLLM 0.30.0.dev0 / vLLM Ascend 0.27.1, torch-npu 2.10.0.post4.

方便的话请按这个格式回一行即可，中英文都欢迎：**卡型与数量 / PCIe 代际和宽度 / P2P 与通信路径 / 模型与量化 / 并行方式 / 并发 / 输入与输出长度 / TTFT / 解码 tok/s / 最有效或无效的尝试**。谢谢！
