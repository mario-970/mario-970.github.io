---
layout: post
title: "大模型技术日报 · 2026-12-10"
permalink: /operator-daily/2026-12-10/
date: 2026-12-10 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **算子内核**：本期唯一新 release 是 cuDNN Frontend v1.35.0，把 batch-invariant attention 扩到 SM120/SM121，并在 SM100/SM103 的 decode 路径支持 NVFP4/FP8 KV cache，RMSNorm 可与 residual add 及低精度量化融成单 kernel。arXiv 侧 12-09 批次 69 篇、另补回 12-08 两篇此前未索引的算子论文；主线是 Blackwell 上的线性/稀疏 attention kernel（Flash-GDN2 在 B200 上 prefill 比 NVlabs Triton 快 2.9–4.5×，8K 起超过 FA4）与长上下文 KV 分层（BiTonic 的 NVFP4 KV 解码 2.60×、UnifiedKV 的跨阶段 KV 池 1.49–1.77×、ASU 把 KV 放 SSD 做 6.25×）。
- **推理框架**：本期无新增 release；vLLM Blog 12-09 的文章是 NIM profile 与 Dynamo 部署，属生态内容，不含新的 kernel/attention/KV cache 实现，未收录。
- **训练框架**：Megatron-LM 本期无新增 release；Armint 的 Armv9 INT8 训练系统与 cuDNN 的 Blackwell MXFP8 MoE 训练支持按来源归入算子内核。

## 一、算子内核

本期唯一新 release 是 cuDNN Frontend v1.35.0；cudnn-frontend 在 12-09、12-10 的两笔 nightly 构建正文自述 *Automated nightly build from NVIDIA-internal CI. Not a supported release.*，不计条目。CUTLASS v4.9.0、cuda.coop.cutlass 0.1.0、TensorRT 11.5、NCCL v2.32.7-1、cuda-python v13.5.1、Megatron-LM core_v0.20.1 等均已在往期收录，NVIDIA Developer Blog 12-09 之后无新文章。

### cuDNN Frontend

- **v1.35.0** — [Release notes](https://github.com/NVIDIA/cudnn-frontend/releases/tag/v1.35.0)：batch-invariant attention 扩到 SM120/SM121（FP16/BF16、head dim 64/128，支持 packed query、paged KV、sink 与 sliding window），Hopper 与 SM100 家族的 decode 支持 page size 1/2/4。SM100/SM103 的 decode 图接受 NVFP4 或 FP8 KV cache（per-tensor 或 per-token/per-KV-head scale），Rubin 的 batch-invariant 引擎也加入低比特 KV。RMSNorm 可与 residual add 融成单 kernel 并同时返回舍入和与归一化结果，还能把 FP8/NVFP4/MXFP4/MXFP8 输出量化一起融进去；Hopper 新增实验性 BF16 grouped GEMM，Blackwell 的 MoeEp 支持 MXFP8 训练前/反向，`nvfp4_qdq_forward` 系列把 NVFP4 量化/反量化融合。

### arXiv

> 本期增量以 `fetch_state` 的 12-09 为基准，查询 submittedDate ≥ 12-07；150 条上限截断了 12-08 批次左端，因此又对 12-08（94 条）与 12-07（79 条）做全量 id 比对：两批分别有 16/8 篇 v1 是上一期抓取时尚未索引的（其余为 v2 修订），其中与算子直接相关的只有 BitExact 与 BiTonic，已并入本期。12-09 批次共 69 篇 v1，逐 id 与往期文章比对无重复。按算子相关性精选 16 篇。

- **[Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell](https://arxiv.org/abs/2612.14177)**（`2612.14177`）：Gated DeltaNet-2 的 per-channel erase/write gate 会带来非正规瞬态放大（训练发散），且 Triton kernel 在 16K 以上落后 FlashAttention-4。Flash-GDN2 用 warp-register secular solver 做固定 D 的最近点椭球投影，配 BF16 `Q_τ` 证书与线性时间隐式 VJP，并用 CuTe DSL/Triton 生成 SM100 kernel 套件（dense 512–128K、varlen、GVA、TP proxy、streaming/tiled-16 decode、FP8 state pooling）；B200 上 prefill 比 NVlabs Triton 快 2.9–4.5×、训练快 3.8–6.0×（显存降 62.7%），8K 起超过 FA4，T=1 decode 比 cuDNN 9.26 FROST 快 4.2–6.1×（6,484 GB/s）。
- **[QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation](https://arxiv.org/abs/2612.14231)**（`2612.14231`）：视频 DiT 的长时空 attention 随序列增长成为推理瓶颈。QUASAR 用 block 相关性分数选 KV block 做精确计算，再用 block 的 key/value 统计估计未选 block 的贡献，并在同一 softmax 归一化下与精确部分合并（Recovery），选择支持全域与外部候选集两种粒度。Wan2.1 在 85% 稀疏度下 VBench AVG5 为 0.8301（dense 0.8347）、端到端 1.54×；720p 下稀疏度 >93% 仍有 2.41×，AVG5 0.8215，与 dense 差 0.0053。
- **[ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models](https://arxiv.org/abs/2612.14391)**（`2612.14391`）：几何基础模型的全局 attention 随视图数平方增长，且每个 query 的 top-key 模式各不相同，固定网格稀疏会打偏。ASAP-3R 无训练地把相似 query 聚类、让每个 query 只 attend 所属簇的 top keys；在 Depth Anything 3 与 VGGT-Ω 上只保留 5% keys 时，512 视图下比 dense 快 7.0×，比此前最快的 training-free 稀疏方法快 1.6×。
- **[BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores](https://arxiv.org/abs/2612.13790)**（`2612.13790`）：NVFP4 KV cache 在 Hopper 上做反量化会吃掉带宽收益。BiTonic 用 FP8 执行流水线跑 NVFP4 KV 解码：固定 scale 的数值准备、在线 paged packing、寄存器直取 K 重建，并用 smoothing 处理重建范围约束，布局匹配的更新让反量化与 attention 共享操作数、无需重排已有 cache。H100 上 2K–128K 上下文解码相对 BF16/FP8/INT4/NVFP4 KV 分别快 2.60×/2.01×/2.29×/2.54×，接入 vLLM 后输出吞吐为 BF16 KV 的 1.83–2.07×。
- **[UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving](https://arxiv.org/abs/2612.15197)**（`2612.15197`）：prefill-decode 分离后 KV 仍全放 decode 侧 HBM，原生稀疏 attention 下容量先于算力成为瓶颈。UnifiedKV 利用 prefill GPU 的空闲 HBM：把配对的 prefill/decode GPU 放同一 NVLink 域，热稀疏 KV 页留 decode、冷页池化到 prefill HBM，并做逐层 KV block 管理、容量感知调度与双粒度缓存，用重叠的 NVLink Switch 取回 kernel 隐藏远端访存；长上下文 agent 负载下 SLO goodput 比纯 HBM vLLM 高 1.49–1.77×、比 HiSparse 高 1.51–1.70×，更严 SLO 下最高 5.30×。
- **[Jumpin' Jack Flash: Enabling Long-context Decoding at Scale with ASU](https://arxiv.org/abs/2612.14543)**（`2612.14543`）：长上下文 serving 把 SSD 当作 HBM/DRAM 之外的 KV 层，但数据中心规模下 SSD IOPS、尾延迟与横向扩展都不够。ASU 用高吞吐控制器加片内复制/感知竞争的 flash 后端做到最高 8 MIOPS、P99.99 读延迟 <289 μs；运行时把批量 KV 请求直接下发设备，并用双 micro-batch 流水线重叠取 KV 与解码。长上下文下吞吐最高为 HBM-only 的 6.25×，已接入 vLLM。
- **[StateCake: Compiling Versioned Recurrent State for Branched LLM Inference](https://arxiv.org/abs/2612.14411)**（`2612.14411`）：固定大小 recurrent state 在并行采样/beam search 的分叉处必须原地更新，整份拷贝会吃爆显存。StateCake 用版本树组织 state：稀疏更新共享继承行、写前 copy-on-write，稠密更新记录日志并按公共前缀建共享 checkpoint；编译器从模型更新规则生成专用 GPU kernel，planner 在显存预算内选最快布局。SDM beam search 峰值分支 state 显存最多降 152×，并行采样比单层 COW 降 32.5×。
- **[Rhapsody: Efficient LLM Decoding at Scale via GPU-CSD Orchestration](https://arxiv.org/abs/2612.14422)**（`2612.14422`）：百万 token 解码时 GPU 算力够但 KV 容量不够，计算存储设备（CSD）容量大但 attention 算力弱；稀疏 attention 的 Lightning Indexer 是计算密集+小 cache，Sparse Flash Attention 是存储密集+有界计算。Rhapsody 把 IDX 放 GPU、SFA 放 CSD，并做 KV 缓存/放置/流水线协同；百万 token、近万亿参数规模下解码吞吐分别是 GPU-only 的 5.8×、CSD-only 的 23×。
- **[Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for Recurrent Language Models](https://arxiv.org/abs/2612.15311)**（`2612.15311`）：在单次前向上求数千个 VJP 时，标准反向 AD 会反复重建 recurrent 反向状态（27B 模型每 prompt 336 s）。CotCache 显式物化并复用低秩更新 recurrent 层的 fixed-primal pullback，把 recurrent core 编译成用 batched GEMM 执行的结构化算子，用无图、layer-major 的扫描一次传播 512 个 cotangent、只保留一个 block 边界；H200 上 5,120 个 cotangent 每 prompt 83.6 s，比参考实现快 4.0×，并保持原 estimator（过度融合的训练 kernel 会扭曲层间排序）。
- **[MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design](https://arxiv.org/abs/2612.15467)**（`2612.15467`）：looped LM 通过重复执行同一 Transformer 栈把计算量与参数量解耦，不同 recurrence depth 对应不同的精度-延迟点。MixLoop 在共享 recurrent backbone 上为每个目标深度单独训练低秩 adapter，并配套 loop 级调度与深度感知显存管理；服务异构算力预算的请求时，吞吐最高为此前 SOTA serving 的 2.36×，延迟更低。
- **[FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs](https://arxiv.org/abs/2612.15379)**（`2612.15379`）：FP4 量化 LLM 的硬件故障韧性此前缺少系统研究，而 ECC 又会吃掉低精度的存储/能耗收益。作者对不同 FP4 方案做 bit-flip 注入，提出兼顾精度、数值保真与容错的 FR-FP4 格式；3% scale 故障下相对困惑度 R_ppl 比仅用 E4M3 scale 的 FP4 低 1.39×，3% 权重故障下比 NVFP4 低 3.96×（LLaMA-3.1-8B）。
- **[CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning](https://arxiv.org/abs/2612.14972)**（`2612.14972`）：逐层独立剪枝忽略了前面层传播来的误差，以及同一 attention 里成对投影被独立剪枝的耦合误差。CoPE 把 post-training pruning 写成一串相依的稀疏投影：用稠密/渐进剪枝双流估计继承残差来修正目标，剪完一个投影后再用它的结果给配对投影定目标与曲率；接在 Wanda/SparseGPT/OBR 上，非结构化与半结构化稀疏下困惑度最多降 46%。
- **[Armint: Efficient INT8 Transformer Training on LineShine's Many-Core Armv9 CPUs](https://arxiv.org/abs/2612.14517)**（`2612.14517`）：Armv9 LX2 的 SME 能加速 INT8 矩阵乘，但量化计算、分层内存与分布式更新缺少系统支持。Armint 把 SME matmul 与 blockwise dequant 融合，运行时按张量生命周期/访问模式在 HBM 与 DDR 间放置，并把梯度同步、参数更新、INT8 权重分发按参数组分流水；三个 Transformer 上单 die 训练比 FP32 快 4.37–5.17×、比 BF16 快 1.98–2.55×，质量与 FP32 相当。
- **[Software Techniques to Accelerate Sparse Layers in Very Large Embedding Models](https://arxiv.org/abs/2612.15081)**（`2612.15081`）：生产级大 embedding 模型的表可达数 TB，不规则动态访问会压垮 TPU SparseCore 这类专用稀疏核。文章总结了在 SparseCore 上落地的编译优化：动态窗口流水线与 vector splitting 提升 scratchpad/HBM 利用率，mod-sharding 与 LEM-aware 调度避免热 vector 聚集，tile-shared work queue 消除尾延迟；Google 生产 LEM 负载上 step time 提升 2.3×。
- **[WattDelta: Power-Aware Speedup Prediction for GPU Kernels and Schedules](https://arxiv.org/abs/2612.14635)**（`2612.14635`）：数据中心 GPU 撞到板级功耗墙后，固件会按近期功耗调频，相邻算子通过共享功耗预算耦合，孤立 microbenchmark 的「kernel 时间可加」假设失效——锁频更慢的 kernel 端到端可能更快，执行顺序本身也会改变运行时间与板级能耗。WattDelta 用锁频运行时间与板级功耗曲线建模 kernel/fusion/schedule 的相互作用；两代 GPU 上对真实 Transformer kernel 设计的方向判断准确率 92.2–99.3%，未见过的短窗口组合中位误差 <0.5%，并解释了控制器锁相平台。
- **[BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts](https://arxiv.org/abs/2612.14014)**（`2612.14014`）：BF16 推理会因 batch、KV layout、kernel 选择与硬件不同而漂移（浮点加法不满足结合律）。BitExact 把 BF16 权重逐位拆成三个有符号 int8 limb 加稀疏残差，用带溢出检查的定点/整数算术执行线性层与非线性，并用整数 Gumbel-max 采样；在 H100 Triton、H100 cuBLAS 与 x86 CPU 上做到 0-bit logit/token 差异，logit 误差比标准 BF16 离 FP32 近 137–5,015×。代价是 H100 上 eager decode 仅 2.57–7.14 tok/s。

## 二、推理框架

本期无新增 release：vLLM v0.35.0（12-08）、vLLM Ascend v0.30.0.post2（12-08）、SGLang v1.0.0（12-04）均已在往期收录。vLLM Blog 在 12-09 发了《How vLLM and NVIDIA NIM Accelerate Open Model Inference》，内容是把 vLLM Recipes 打包成 NVIDIA NIM profile、以及用 Dynamo 做 Kubernetes 部署，属生态与部署，未涉及新的 kernel/attention/KV cache 实现，按规则不收录。

## 三、训练框架

本期无新增：Megatron-LM `core_v0.20.1` 已于 12-07 收录，此后无新 release。Armint 的 Armv9 INT8 训练系统与 cuDNN Frontend 的 Blackwell MXFP8 MoE 训练支持按来源归入算子内核。
