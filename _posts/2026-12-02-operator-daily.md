---
layout: post
title: "大模型技术日报 · 2026-12-02"
permalink: /operator-daily/2026-12-02/
date: 2026-12-02 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：CUDA 开源仓 Release Notes（算子）、芯片动态、arXiv 算子内核论文。

## TL;DR

- **注意力 serving 的压缩与稀疏化同时推进**：SealKV 把 trellis 编码搬进 KV cache，配融合 dequant-attention kernel，2-bit 下显存缩 **6.6×**、vLLM 64K 解码吞吐达 BF16 的 **3.44×**；AttnEx 按层分配 indexer head，8×H200 上 1M token TTFT 快 **1.76×**；DBA 的块稀疏 kernel 在 128K prefill 上比 FA2 快 **2.07×**；PickPack 把 Pack/Pick 两个算子塞进单趟 FlashAttention，训练无关扩到 400 万 token。
- **量化侧的关键变量从「位宽」转向「步数与 kernel 是否跟得上」**：STORK 在 B200 成本模型下发现固定预算内「更多 8-bit 步」全面胜「更少 FP16 步」，但现成 PyTorch kernel 兑现不了这个优势；GHA 用数据驱动的 Hadamard 对齐替代随机符号翻转，KV-cache 量化收益最大；Gated DeltaNet 的 recurrent state 靠共享 value basis + 低秩残差压到 **9.17×**。
- **kernel 工程本身也在被工具化**：LASSI-Verify 在 16 个 HeCBench CUDA kernel 的 350 个 LLM 改写变体上抓出全部 **13** 个 oracle 缺陷（LLM judge 漏掉 3 个）；Cholesky 白化算子的 rank-1 更新从 O(r³) 降到 O(r²)，B200 上 r=65536 快 **113.4×**；CUTLASS **v4.9.0** 带来 Operator API v0.4.0 与 Rubin/FP6 支持。

## 一、CUDA 开源仓 Release Notes（算子）

### CUTLASS

- **v4.9.0** — [链接](https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0)：**Operator API 升到 v0.4.0**——Python 侧新增 `cutlass_profiler`；Blackwell grouped GEMM 扩到 MoE 权重梯度（K 偏移 + 可选输出累加）与 MXFP8/MXFP4/NVFP4 块缩放（含 per-expert NVFP4 scale），并支持行列主序与 `offsets_value_divisibility` 提示；新增 PDL/数据驱动同步、GEMM 内融合 SwiGLU/GEGLU/ReGLU、免 GPU 编译（fake tensor + `DeviceProperties`）、运行时 `PerformanceControls`（split-K、rasterization、swizzle、PDL），非 EFC 算子的启动开销降约 **50%**。
- **v4.9.0（CuTe DSL 与正确性）** — 同一 tag：CuTe DSL 增加 Rubin 低延迟与 FP6 吞吐支持（TMA load with validity reporting、FP4 MMA 的 2:4 结构化稀疏、dense FP6 MMA K=64、tcgen05 early A release、preferred/fallback cluster shape），EFC 增加 Blackwell 块缩放 MXFP8 与 Rubin 变体，并实验性支持 LTOIR 链接；**破坏性正确性修复**：grouped/pointer-array GEMM 的 TMA descriptor 竞争要求 4.8 内核显式调用 `cute_ext.tma_update(tensor)`。已知问题里明确警告 CUDA toolkit 对部分 packed FP8/混合输入指令会生成错误代码，暂以报错代替静默改写。

> 同期另有 cudnn-frontend 的 nightly 自构建 `v1.34.0.dev86902192`（12-01 20:01 UTC），正文自述 *Automated nightly build… Not a supported release.*，不作条目。

## 二、芯片动态

- **[NVIDIA and AWS Bring Vera Rubin to General Availability on Amazon EC2](https://blogs.nvidia.com/blog/aws-vera-rubin-general-availability-amazon-ec2-agentic-physical-ai/)**（12-01）：搭载 Vera Rubin 的 EC2 P7 UltraServers / 实例（含 Vera Rubin NVL72）在 AWS 正式可用，面向训练、推理与 agentic AI；属新硬件平台投放，稿件未披露 kernel/算子层面的变化。同日另一篇 agentic 数据处理参考架构为应用侧方案，按既有口径丢弃。

## 三、arXiv 论文（算子内核）

> 本期增量以 `fetch_state` 的 12-01 为基准，查询左界 11-30，返回 **150 条**并顶到 `max_results`，覆盖 `2026-11-30T11:13Z`–`2026-12-01T18:59Z`。与上期快照逐 id 比对：**114 条为新索引条目**（上期已核的 36 条 2611.41xxx 11-30 晚批不再重复），其中 12-01 提交 84 条、11-30 晚批 30 条。12-01 的 84 条正好卡在当日 14:00 ET 公告截止（`18:59Z`），当日投稿完整；12-02 投稿尚未进入索引，留待下期。按算子开发相关性精选 11 篇。

- **[SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference](http://arxiv.org/abs/2612.02036v1)**（`2612.02036`，cs.LG/cs.AI，12-01）：把 trellis 编码量化搬进持续增长的 KV cache：每个 block 等 token 到齐后一次性「封存」编码，从而把编码器与最新 token 解耦，并暴露邻居 token 共享、旋转消不掉的 per-channel offset。配套融合 dequant-attention kernel 直接在寄存器里从码字重建 value、不回写显存；无校准下 3-bit 起基本无损，2-bit 显存缩 **6.6×**、Qwen3-14B 仅掉 0.37 分，接进 vLLM 后 64K 解码吞吐 4-bit **2.81×**、2-bit **3.44×** BF16。
- **[PickPack: Scaling Context Extension To Millions Of Tokens With Sparse Attention](http://arxiv.org/abs/2612.01902v1)**（`2612.01902`，cs.LG/cs.AI，12-01）：在单趟 FlashAttention 里组合两个算子——Pack 把每个 query-key 对映射回训练窗内的相对位置以消除超长上下文的分布外偏移，Pick 用 pre-softmax logits 动态决定跳过哪些 key block。50% 稀疏下八个 Qwen3 规模中七个更准、最高快 **1.2×**；128K–1M token 比官方 recipe 准 **1.0–11.0 分**，400 万 token（Qwen3.5-9B 训练窗的 16×）仍高 11.6 分。
- **[Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation](http://arxiv.org/abs/2612.01823v1)**（`2612.01823`，cs.LG/cs.AI/cs.PF，12-01）：训练无关的动态块稀疏注意力：用 dual-band 采样 + tensor folding 的轻量估计器挑重要 block，再以紧凑 block mask 驱动硬件对齐的稀疏 kernel，跳过未选中 block 的计算与访存。Llama-3.1-8B、128K 上下文下 prefill 比 FA2（A100）快 **2.07×**、比 FA3（H20）快 **1.82×**；RULER 平均仅低 0.5 分，LongBench 高 0.23 分。
- **[AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k](http://arxiv.org/abs/2612.01233v1)**（`2612.01233`，cs.DC/cs.CL/cs.LG，12-01）：按每层注意力覆盖率给 indexer 分配 head 数（DeepSeek-V3.2 的 64 head、GLM-5.1 的 32 head 降到约 **15**），并把 key 打分与精确 top-k 融合、只写出存活候选，减少 indexer 算力与 score-matrix 显存竞争。8×H200 的 vLLM 上 128K 内 TTFT 最高快 **1.52×**，1M token、512 MB score 预算下快 **1.76×**，八个 128K 基准质量与原 indexer 相当。
- **[STORK: STeps Or Reduced-precision Kernels?](http://arxiv.org/abs/2612.02199v1)**（`2612.02199`，cs.LG/cs.CV/stat.ML，12-01）：问固定算力预算该花在「更多低精度步」还是「更少全精度步」。作者推导出扩散采样 ELBO 的逐步可分形式，并证明沿用 FP 调度会把调度相关项放大为 `1+CV²(√r̃)`；在 B200 成本模型下，六个文生图 backbone 的 **12/12** 组权重位宽都是更多 8-bit 激活步胜更少 FP16 步，而 4-bit MXFP4 在 PixArt-α/SDXL 上掉点。关键结论是现有 PyTorch kernel 还兑现不了这个理论成本优势，需要专门的 reduced-precision kernel。
- **[Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization](http://arxiv.org/abs/2612.01389v1)**（`2612.01389`，cs.LG/cs.AI，12-01）：用校准数据构造 signed-permutation 预条件子，替代量化前随机符号翻转的 Hadamard：先取池化代表激活，再在平坦目标上贪心搜索，目标固定后对齐步有解析最优解。方法训练无关、推理几乎零额外开销；后量化质量优于随机 Hadamard，**KV-cache 量化收益最大**、隐状态次之，并讨论了共享预条件子跨激活源迁移的条件。
- **[Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual](http://arxiv.org/abs/2612.02307v1)**（`2612.02307`，cs.LG/cs.AI/cs.CL，12-01）：为 Gated DeltaNet 的 per-request recurrent state 学一份跨层共享的 value basis，再配生成时按需更新的低秩残差；每次写入至多引入一个新方向，读取更新后的因子后做谱截断或单次平面旋转。Qwen3.5-2B batch 8 下 INT8 系数相对 dense FP32 state 压缩 **9.17×**（含 basis 与 scale），4K prompt 的 RULER 仅低 0.09–0.26 分；batch 64 的 INT8 Plane 变体 **9.49×**，CUDA Graph replay 下解码吞吐接近 dense。
- **[LASSI-Verify: Adaptive Empirical Verification of LLM-Generated Parallel Scientific Code Transformations](http://arxiv.org/abs/2612.00686v1)**（`2612.00686`，cs.AI/cs.DC/cs.PL/cs.SE，12-01）：针对 LLM 改写的并行科学代码（含 CUDA kernel）做经验验证：以源程序可观测行为为规格，分不变量断言、观察等价、蜕变关系三层，并加 seeded witness chain 防止模型删掉计时工作来伪造加速。在 16 个 HeCBench CUDA kernel 的 350 个自纠正变体上，框架拒绝了 oracle 标出的全部 **13** 个缺陷，而纯 LLM judge 放过了其中 3 个。
- **[QWER: Quantized Weights and Errors in Reasoning at Three Bits](http://arxiv.org/abs/2612.01177v1)**（`2612.01177`，cs.LG/cs.CL，12-01）：用 Qwen3-4B-Thinking 自己的推理轨迹校准 3-bit GPTQ：AIME 2025 从 **77.5% 掉到 55.0%**（-22.5 分），平均输出长度只 +3.1%，但每个正确答案的 token 成本 **+45%**，说明掉分主要来自解不出的题而非话变多。按 KL 重加权 GPTQ Hessian 可把留出集 KL 降 6.7%/7.3%，但能否换回准确率尚未验证；属单模型单基准的诊断 + 负结果。
- **[Quantization Everywhere with Rotated Fourier Surrogate](http://arxiv.org/abs/2612.00568v1)**（`2612.00568`，cs.LG/cs.AI，11-30）：用频域解析反射量化算子的阶梯结构，替代 STE 的恒等导数：Rotated Fourier Surrogate 保持前向/反向一致、梯度良态且计算便宜，配优化 kernel 后开销可忽略。即插即用于整数/浮点、权重/激活、QAT/QAD/PTQ，覆盖 LLM、扩散语言模型、ViT 与 CNN，一致优于强量化基线。
- **[It Cancels: $O(r^2)$ Cholesky Updates for Whitened Operators](http://arxiv.org/abs/2612.00246v1)**（`2612.00246`，cs.LG/cs.MS/math.NA/stat.ML，11-30）：对白化算子 `A_w = L⁻¹ML⁻ᵀ` 的 rank-1 更新，利用增广 Givens 旋转两侧的 `L` 因子精确抵消，把原本 O(r³) 的重新分解降到 **O(r²)**（零填充矩阵双侧旋转 + rank-1 修正），并给出稳定性界与 C++/CUDA/Triton/MLX/Metal 实现。流式稀疏 GP、在线贝叶斯优化与自然梯度预条件上精度与全量重分解一致，最高 **5.4×** 加速；B200 上 r=65536 的不对称更新比重新白化快 **113.4×**。
