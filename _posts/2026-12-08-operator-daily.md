---
layout: post
title: "大模型技术日报 · 2026-12-08"
permalink: /operator-daily/2026-12-08/
date: 2026-12-08 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **推理框架**：vLLM v0.35.0 包含 1,709 个提交，默认构建切到 CUDA 13.2.1 + FlashInfer 0.7.6.post1、镜像升级 Python 3.14 与 ROCm 10.1；Blackwell 上 Qwen4Exp FP8 QSA decode 2.63×、GLM-5.3-Flash 默认 `latency_specialized` +27.0%，Hopper 补齐 MXFP4/block-FP8 MegaMoE；AMD 侧 DeepSeek-V4.1-Flash MonoKernel 在 8×MI300X 上 c=1 快 2.16×。
- **算子内核**：CUDA 各仓本期只有 cuda-python 13.5.1 维护补丁；arXiv 补录 12-05～12-07 三个完整批次共 138 条，稀疏 attention 与 KV 管理是主线——FlashSDA kernel 快约 3×、SCALE 把 128K serving 的 TTFT 降 37.4%、Sieve 的 FP8 KV 晚物化快 1.43×、GALA 把 FP8 KV 压 8×，另有 Ascend NPU 的 VSA kernel 重写与 SamePath 跨厂商 bit-identical 推理。
- **训练框架**：Megatron-LM 本期无新增 release。

## 一、算子内核

CUDA 各仓本期无新的实质 release：cudnn-frontend 在 12-07、12-08 各有一个 nightly 构建，正文自述 *Automated nightly build from NVIDIA-internal CI. Not a supported release.*，不作条目。

### cuda-python

- **v13.5.1** — [链接](https://github.com/NVIDIA/cuda-python/releases/tag/v13.5.1)：`cuda-bindings` 与 `cuda-python` 的维护性补丁，正文只给出 PyPI/Conda 与 release notes 链接，未列出具体变更。

### arXiv

> 本期增量窗口以 `fetch_state` 的 12-07 为基准，返回 12-05～12-07 三个完整批次共 **138 条**（未顶到 `max_results=150`）：12-05 35 条、12-06 37 条、12-07 66 条（截至 18:59Z 公告截止）。12-05 抓取时 arXiv 索引仍停在 12-03，12-07 只补录了 12-04 批次，故这三批均为往期未收录；逐 id 比对无重复。按算子相关性精选 14 篇。

- **[Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention](https://arxiv.org/abs/2612.08728)**（`2612.08728`）：把 GDN 的每头单一 decay gate 改为每 16 个 key channel 一组，使 chunkwise delta-rule 的注意力矩阵仍能整块走 GEMM，既不必像 KDA 那样逐元素算 decay、也不像 Kimi K3 那样给每步 decay 加下界。配套 Blackwell kernel FlashSDA 在 8k 序列上 forward+backward 比 Flash Linear Attention 的参考 KDA kernel 快约 3×；35B 模型 8k 预训练端到端墙钟时间少 24.3%，训练 loss 与 KDA 相差 0.1% 以内。kernel 已开源。
- **[Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs](https://arxiv.org/abs/2612.09048)**（`2612.09048`）：针对 indexer-based 稀疏注意力的索引开销，按 key 离散度自适应切分/合并 chunk（高离散区域切细、同质邻域合并），并保留 mean 表示与 token 级 indexer 做精确 refine。相同 chunk 数下 Top-2,048 recall 提升 0.32–2.37 pp；64-token 配置把 RULER 从 65.6 提到 83.5、LongBench-v2 从 46.4 提到 50.4，128K serving 上 TTFT 比 flat DSA 降 37.4%（20.963 s → 13.120 s）。
- **[MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving](https://arxiv.org/abs/2612.09588)**（`2612.09588`）：把 sparse attention 的 KV 放到 HBM-SSD 分层，用训练好的 2-layer lookahead 直接产出 attention 实际选择的 block，把「选择」与「取数」拆成两个窗口；索引常驻 HBM，缺失块按 4 KiB 页从 SSD 异步取，由 GPU 驱动批量传输。MiniMax-M4 上保持精度与 HBM 级吞吐，对比 Janus 输出吞吐 1.5–1.8×、每 token 延迟降 48–52%。
- **[CMoE: Coarse-Grained Structured Sparsity in LLMs for Efficient Compute and Data Movement](https://arxiv.org/abs/2612.09817)**（`2612.09817`）：列划分 MoE——把 FFN 权重按列切成 E 个 expert、每个 token 路由 k 个，注意力层则把头当作 expert，直接获得 k/E 的计算与权重搬运削减；再加 logit bias 让连续 token 复用 expert 选择。1B LLaMA 2/Falcon 在 50%/75% 稀疏度下困惑度仅小幅变化，250M–13B 均有端到端加速。
- **[MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment](https://arxiv.org/abs/2612.09934)**（`2612.09934`）：把 MiniMax-H3 的 Video Sparse Attention 从 GPU tiling 改为适配 Ascend Cube 的分组选块：将散落的 KV block 打包成 dense tile，并配合跨分辨率蒸馏、Bezier 风格 refine、层剪枝、量化与 AdaLN 预计算。单张 910B 上 124/345 帧视频相对原实现 24.7×/66.3× 加速，并可在手机 NPU 上运行。
- **[Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling](https://arxiv.org/abs/2612.10092)**（`2612.10092`）：把稀疏 mask 表示成 sink/local band、竖线、对角线、key block 等结构化原语的组合，按 head 与 prefill chunk 用共享 probe 估计各原语覆盖的 attention mass，在延迟预算下求解带常数近似保证的贪心覆盖，并用 conformal risk control 约束欠覆盖概率；单一 kernel 执行任意组合。RULER/LongBench-64K 达 85.8/44.3，TTFT 2.10×，欠覆盖率 4.6%（目标 5%）。
- **[GALA: Global Amortized Latent Attention for KV Cache Compression](https://arxiv.org/abs/2612.10105)**（`2612.10105`）：针对 looped 模型跨 recurrent pass 的 KV 冗余，在第一次 full-attention 时编码一份共享 global base，后续 pass 只存 FP8 量化条件化的 stage residual。26.40B looped MoE 上只增加 0.060% 瓶颈参数，把 FP8 KV 压 8× 到 2.25 KiB/tok，六项基准保留 99.1% 精度（-0.71 pp）。
- **[GPU-Initiated CPU Expert Offload on Intel GPUs: Device-Side Hand-off Pitfalls and the Exposed CPU Step](https://arxiv.org/abs/2612.10247)**（`2612.10247`）：把 Ostinato 的 device-side mailbox 搬到 Intel GPU + SGLang/kt-kernel AMX expert。Arc Pro B60 不声明 host 共享内存原子性，原子读会丢 76–84% 的 CPU 更新；把完成字放 device memory 再映射到 host 后，213.2 万次往返全部正确，每次约 10 μs。Qwen3-30B-A3B（61 GB）在 24 GB B60 上 token 延迟 16.2–17.0 ms，对比 host 编排的 24.1–25.6 ms 为 1.42–1.58×；同时把 CPU expert 步从 277 降到 166 μs/层。
- **[Coarse-to-Sparse Diffusion for Efficient Image and Video Generation](https://arxiv.org/abs/2612.10446)**（`2612.10446`）：利用图像/视频功率谱随去噪从低频结构转向高频细节的规律，训练-free 地逐步提高分辨率并局部化 attention，只需两个超参。图像最高 12.8×、视频 7.6×，配合 few-step 蒸馏达 86.6×，并可加速 world-action 模型而保持成功率。
- **[CoSR: Memory-Efficient FP8 Training for Multitask Reinforcement Learning](https://arxiv.org/abs/2612.10972)**（`2612.10972`）：FP8 actor-critic 里确定性写回会吞掉小于量化步长的更新，独立 stochastic rounding 又会让前/反向矩阵运算与 Adam 一、二阶矩的舍入误差累积；CoSR 按算子相关性联合协调舍入误差（保持逐元素概率与无偏），且不需要 per-parameter 补偿 buffer。训练状态与峰值 GPU 显存分别降 73.69%/62.84%。
- **[Adaptive accuracy-driven parameter selection for the Ozaki-II scheme and its application to block LU factorization](https://arxiv.org/abs/2612.11504)**（`2612.11504`）：Ozaki-II 用中国剩余定理把高精度矩阵乘拆成一串整数 GEMM；按精度与重构约束自适应选择两个输入矩阵的定点位宽，并把 block LU 的舍入误差分析用于逐次 trailing update 的精度调度，减少所需整数矩阵乘次数，同时给出 normwise/componentwise 后向稳定性。
- **[SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](https://arxiv.org/abs/2612.11575)**（`2612.11575`）：在 runtime 调度、kernel/编译器、指令集与 Tensor Core 各层强制「同一输出值由相同顺序的相同算术产生」，实现 BF16 checkpoint 在 NVIDIA 与 AMD 上 bit-identical 推理。分 Family/Cross/XV 三档，跨 8 种 GPU、4 个模型保留同厂商 60–81%、跨厂商最高 55% 的默认吞吐，比 SGLang 同 GPU deterministic 模式最高快 2.6×/2.0×。
- **[TriBIT: Triangle Counting Using Binary Tensor Core Operations](https://arxiv.org/abs/2612.11591)**（`2612.11591`）：用 bitmap 压缩图结构并调用 Tensor Core 的 bitwise 操作做三角形计数，绕开稀疏图预处理与 CPU-GPU 数据搬运。SuiteSparse 810 个稀疏图上几何平均加速 4.63–213.61×；32 GPU 处理超过 1,280 亿条边，吞吐 3,810 亿三角形/秒。
- **[Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill](https://arxiv.org/abs/2612.11674)**（`2612.11674`）：面向 agentic prefill 的 FP8 KV 晚物化 attention 算子：indexer 选完后，在 GPU 上按请求决定「只转换被选中的并集」还是「整段转换」，并把转换藏进 persistent kernel 的专用 warp group。输出与整段转换 bitwise 一致；仅含 append 的 prefill 步比 whole-context 转换 + FlashMLA 快 1.43×，平均 1.32×。

## 二、推理框架

### vLLM

- **v0.35.0** — [链接](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)：1,709 个提交。默认 CUDA 构建从 13.0 升到 13.2.1（FlashInfer 0.7.6.post1），全部 release 镜像默认 Python 3.14，ROCm 镜像与 wheel 升级到 ROCm 10.1（AITER v0.1.30.post2、MORI v1.2.4）。NVIDIA 侧：GLM-5.3-Flash 在 GB300 默认开启 `latency_specialized`（+27.0% E2E 吞吐），跳过未使用的 MTP post-attention 行（+4.2%），Hopper 上融合 all-reduce + mHC + RMSNorm（+8.7%）；MiniMax-M3.1-Flash 的 CuTe DSL 专用 decode 在并发 1 时快 32–33%；Hopper SM90 通过 DeepGEMM 与 FlashInfer MoE-EP 支持 MXFP4 与 block-FP8 的 MegaMoE；Qwen4Exp 的 Blackwell FP8 QSA decode/verify 2.63×、prefill 1.37–1.42×；copy-engine PP 传输默认走 NVLink，`flashinfer_nvlink_one_sided` all2all 在 Blackwell/Rubin 默认开启（Qwen3.5 397B NVFP4 PD serving +10.5%）。AMD 侧：DeepSeek-V4.1-Flash TP8 `--monokernel` 在 8×MI300X 上 c=1 decode 2.16×、c=4 1.71×；per-tensor FP8 KV cache 容量 +12.5%、吞吐最高 +7.6%；`mxfp4_mla` KV 每 GiB 存 3.76× tokens；Kimi-K3 MonoKernel decode 在 MI355X c=1 输出吞吐 +46.2%。

### vLLM Blog

- **[vLLM Sleep Now Gives the Trainer the Whole GPU, Leaving Just 3 MiB](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu)**（12-07）：sleeping engine 每卡残留显存从 16,730 MiB 降到 3 MiB，首轮之后 sleep 3–6 s、wake 4–7 s，精度不变，使训练器可在同一批 GPU 上拿到几乎全部显存。
- **[MixFusion in vLLM-Omni: Mixed-Resolution Batching for Diffusion Serving](https://vllm.ai/blog/2026-12-07-mixfusion)**（12-07）：把 mixed-resolution batching 的通用机制从模型适配中拆出来，作为 vLLM-Omni 扩散 serving 的可复用抽象，并给出当前 Qwen-Image 集成的评测。

> vLLM Ascend `v0.30.0.post2`（12-08）的 release 正文与 12-07 已收录的 `v0.30.0.post1` 完全一致（仅头部与末尾截断不同，KV Pool 修复、MXFP4、A5 镜像等已在上一期报道），不重复计入。

## 三、训练框架

### Megatron-LM

本期无新增 release；`core_v0.20.1` 已于 12-07 收录。
