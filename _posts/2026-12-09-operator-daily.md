---
layout: post
title: "大模型技术日报 · 2026-12-09"
permalink: /operator-daily/2026-12-09/
date: 2026-12-09 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **算子内核**：CUDA 各仓本期无新的实质 release；arXiv 补录 12-08 批次 79 篇与 12-07 追补 12 篇，精选 16 篇。主线是稀疏与低精度 kernel——Spartan 把 block-sparse SwiGLU MLP 做成 IO-aware Triton kernel（A100 batch-1 decode +33–57%），StripeAttn 用 zero-copy Paged FlashAttention-3 让 MiniMax-H3 端到端提速 1.767×，Certunda 以可证明的正确舍入让 Llama-3.1-8B 在 H100 与 MI300X 上输出 bit-identical。
- **推理框架**：本期无新增 release（vLLM v0.35.0、vLLM Ascend v0.30.0.post2、SGLang v1.0.0 均已在往期收录），vLLM Blog 也无新文章。
- **训练框架**：Megatron-LM 本期无新增 release；FacetMoE 等 MoE 训练系统论文按既定归类规则放进算子内核的 arXiv 小节。

## 一、算子内核

CUDA 各仓本期无新的实质 release：cudnn-frontend 在 12-08 有两笔、12-09 有一笔 nightly 构建，正文自述 *Automated nightly build from NVIDIA-internal CI. Not a supported release.*，不作条目；CUTLASS v4.9.0、cuda.coop.cutlass 0.1.0、cuda-python v13.5.1 等均已在往期收录。NVIDIA Developer Blog 12-08 的两篇（GPU 节点健康验证、Amazon Ergo coding agent 部署）属于运维与上层应用，不涉及内核实现，未收录。

### arXiv

> 本期增量以 `fetch_state` 的 12-08 为基准，查询 submittedDate ≥ 12-06；150 条上限截断了 12-06 全部与 12-07 03:32Z 之前的条目，这部分落在上一期（138 条，未顶上限）的覆盖范围内。实际候选为 12-07 追补的 12 篇新 v1（另有 2 篇 v2 修订不计）与 12-08 批次的 79 篇 v1，共 91 篇，逐 id 与上一期比对无重复。按算子相关性精选 16 篇。

- **[Blaze: Portable ML Compilation From Plain Loops for Humans and Agents](https://arxiv.org/abs/2612.13627)**（`2612.13627`）：算子用带类型的标量循环（`.blz`）写、调度用声明式语言（`.lum`）描述，再经 MLIR 降到 CUDA/PTX、ROCm/HSACO、Metal、Arm SME、x86-64/NEON 与 ANE 六个原生后端，内置 23 种量化格式并把 autodiff 放在 fusion 之前。编译链带四重校验（Lean 4 定理、逐编译 Z3/IR 检查、float64 影子运行等）；在 Blackwell、MI350X、Apple Silicon 与 x86 上性能对齐或超过 torch.compile 与专用推理引擎，且不链接任何厂商数学库。
- **[From Unstructured Sparsity to Structured Execution for Sparse-Dense Matrix Multiplication on CPUs](https://arxiv.org/abs/2612.13422)**（`2612.13422`）：用分层位图 tile（HiBIT）把 CPU 上的不规则稀疏矩阵转成结构化 SIMD 执行，提供「输出复用」与「稠密输入复用」两种视图，再按矩阵结构、数据搬运估算与硬件特征静态二选一（不跑双 kernel、不搜索），选择准确率 85.52%。相对基线 SpMM 提速 1.45–5.53×，HiBIT 的压缩率在所有对比格式中最高。
- **[vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics](https://arxiv.org/abs/2612.13120)**（`2612.13120`）：在 Radeon 8060S 集显（gfx1151）上用单一 HIP 引擎跑 11 个 VLA 策略，针对 VLA 单次调用中行数很少的 GEMM/attention 重写 kernel；比 CPU 参考实现快 7.9–22.7×、比 vla.cpp 的 ROCm 后端快 2.4–8.1×、比同卡最佳 PyTorch 配置快 1.7–3.7×，每次推理能耗低 3–13×。消融显示收益来自 kernel 形状而非 launch 开销（graph capture 只影响 ≤2%），每版发布都对上一版做 bit 级回归。
- **[Trajectory-Aware Precision Scheduling for FP4 Attention in Video Diffusion Transformers](https://arxiv.org/abs/2612.13017)**（`2612.13017`）：video DiT 的 FP4 attention 在固定「高精度调用预算」下，该把精度花在哪些去噪步？TAPS 用精确的终态误差分解表明关键是调度扰动在后续所有去噪更新后投影到参考方向上的分量，于是对每条候选轨迹完整去噪、与 BF16 轨迹比较后贪心构造两段式调度。Wan2.1-1.3B 上 TAPS-Plus 追回 FP4 与 BF16 间 77.0% 的 VBench Avg5 差距，调度可跨 prompt 复用并迁移到 14B，在 HunyuanVideo-1.5 上独立构造也把 Avg5 从 0.7707 提到 0.7832。
- **[FacetMoE: Rethinking MoE Training for Fine-Grained Experts](https://arxiv.org/abs/2612.12992)**（`2612.12992`）：细粒度 MoE 让每 token 激活更多更窄的 expert，稀疏通信趋于稠密、routing 与激活搬运成为新瓶颈。FacetMoE 用硬件辅助的 AllGather/ReduceScatter 把 token dispatch 与 routing 解耦以重叠通信，router 的高精度计算借窗口累加 + FP32 合并在 Tensor Core 上完成，MXFP8 expert 计算用 kernel 融合、共享 FP8 表示与片上 activation replay 降访存与临时存储。MoE 层最高 2.50×，端到端训练吞吐达 Megatron-Core BF16 All-to-All 的 2.00×；120B 的 Nemotron 3 Super 在 64 卡上继续预训练，比 MXFP8 HybridEP 快 1.38× 且峰值显存低 22–54%。
- **[Architecture-aware Kimi Delta Attention Inference on AMX CPUs](https://arxiv.org/abs/2612.12960)**（`2612.12960`）：把 GPU 上的 KDA kernel 直接搬到 Intel AMX CPU 会遇到三重「架构反转」税：prefill 显式求逆的计算税、跨 chunk 片外 staging 的访存税、decode 头内切片的同步税。作者改为围绕单核私有 L2 的整头局部性重写——prefill 用头内 chunk 串行递推 + 无同步的 value 维并行，decode 用融合的整头顺序执行；Kimi Linear 48B-A3B 在 64 核 Xeon AMX 上 prefill kernel 快 2.66–3.21×、decode kernel 快 1.17–1.59×。
- **[Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving](https://arxiv.org/abs/2612.12957)**（`2612.12957`）：全自动 agent 框架，按具体 model–GPU 组合搜索量化方案，并与底层 GPU kernel 协同设计以吃满原生硬件原语。4 小时探索即在同等下游精度下越过 SoTA 的 Pareto 前沿：RTX PRO 6000 上比 MACaQ 快 1.26×，H200 + vLLM 上比 NVIDIA NVFP4 快 1.23×。
- **[Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention](https://arxiv.org/abs/2612.12939)**（`2612.12939`）：线性注意力按通道剪枝 recurrent state 时，有限校准窗口会让 Fisher 重要性低估「记忆长度远大于窗口」的头，这个偏差在困惑度上几乎看不出、却直接伤检索。Corrected Fisher 用每头记忆长度与窗口长度解析修正重要性；Gated DeltaNet 1.3B 上仅 2K token 校准即达到 32K 窗口 Fisher 的检索表现，30% keep ratio 下 A100 batch 256 端到端解码提速 2.03×，修正思路也可缓解 recurrent-state 量化的同类偏差。
- **[A Tile-Based Sparse Grouped-Query Attention Accelerator for Long-Context LLMs](https://arxiv.org/abs/2612.12722)**（`2612.12722`）：THiS 是 tile 粒度的分层稀疏 GQA 算法与加速器：tile-major 执行支持逐头独立剪枝与按需的跨头 K 复用，在线更新的 attention score 上界用于 tile 内 block 过滤与渐进 token 剪枝，高比特 QK 部分和又复用于完整分数计算以减少访存与算力。相对 Sanger 提速 10.91×、能效高 17.26×。
- **[Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations](https://arxiv.org/abs/2612.12468)**（`2612.12468`）：不改 kernel 顺序，而是「规定结果」：保留快速 Tensor Core 运算，用经硬件验证的误差模型证明大多数输出已正确舍入，只对剩余 2–8% 的线性层输出重算；attention 用整数 base-2 running max 让 FlashAttention 的 BF16 概率与 tiling 无关。实现让 Llama-3.1-8B 在 H100 与 MI300X 上跨 batch、TP 度与解码模式输出 bit-identical；MI300X 生成、H100 重算的 RL rollout 每个 log-prob 都一致，而 vLLM 与 Hugging Face 在 90% 以上 token 上不一致。
- **[Very Low-Precision Preconditioners for Least Squares on GPUs](https://arxiv.org/abs/2612.12467)**（`2612.12467`）：高瘦正则最小二乘的法方程 Gram 矩阵可以用 4/8-bit 乘加，但需要先知道何时精度够用。文章按每个元素的舍入误差均值/方差/上界，给出跨浮点、block floating-point 与定点格式的统一误差界；stochastic rounding 把平方舍入误差补到对角并在转换时精确扣除，由此在求解前选格式，再用舍入 Gram 的 Cholesky 因子为 LSQR 预条件。B300/H200 上特征数 ≥8,192 时比 16-bit Gram 基线快 2.3×、比 TF32 快 4.1×，且判定合格的配置都在三次数据遍历内达到精度目标。
- **[StripeAttn: Continuous Temporal Stripes for Training-Free Sparse Attention in Joint Audio-Video Generation](https://arxiv.org/abs/2612.12344)**（`2612.12344`）：联合音视频 DiT 里 attention 占 MiniMax-H3 去噪时间的 66%，StripeAttn 保持 text 与 audio attention 精确、只稀疏化 video token 之间的注意力：用连续时间条纹 + 局部窗口保住局部运动与音画一致，多模态 router 借 text/audio/video query 检索语义对齐的视频块，并以 zero-copy Paged FlashAttention-3 直接访问散落 key，把理论稀疏度兑现成墙钟收益。端到端 1.767×，VBench Total 从 80.74% 升到 82.21%。
- **[BLADE: Block-Level Adaptive Mask Discovery with Error Compensation](https://arxiv.org/abs/2612.12170)**（`2612.12170`）：N:M mask 选择要么便宜要么好：一次性剪枝与 MaskLLM 之间差距很大，而后者在 2:4 下要上千 GPU 小时。BLADE 把全模型 N:M 压缩拆成逐 block 的局部求解——每个 block 的输入取自已压缩流、对稠密模型输出做误差补偿，块内用 Gumbel-softmax 搜 keep-pattern 后再在冻结 mask 下重优化存活权重；搜索中只有 sign-based Lion 能稳定迁移。BLADE-Full 以约 1/26 显存和 1/49 GPU 小时达到 MaskLLM 的 2:4 精度，4:8 下比最强一次性基线高 2.0–3.5 pp。
- **[Bicameral: Memory-Efficient Transformer via Latent Tensor Rematerialization](https://arxiv.org/abs/2612.12167)**（`2612.12167`）：Latent Tensor Rematerialization 把权重矩阵变成由小型学习解码器按需生成的「可重算激活」，从而直接减少存储的参数与优化器状态，而不是降低精度；生成用掉的是富余算力。2B 有效参数的 Bicameral 在 10B 与 40B token 上困惑度和 zero-shot 均对齐未压缩基线，存储参数减 50%、训练显存最多降 48%，全精度参数还可继续叠加量化。
- **[Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100](https://arxiv.org/abs/2612.12081)**（`2612.12081`）：SwiGLU MLP 的稀疏权重若仍走 dense kernel，零元素照样被存储、读取和相乘。Spartan 是 Triton 写的 IO-aware block-sparse matmul，把保留块连续打包使访存随保留权重缩放，并把 gate、up 与激活融进同一次 launch；Qwen3-8B batch-1 decode 在 50–80% MLP 稀疏度下 H100 提速 21–40%、A100 33–57%，显存最多减半，decode 上超过 NVIDIA 2:4 稀疏 kernel 并追平降宽 MLP。
- **[Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning](https://arxiv.org/abs/2612.12340)**（`2612.12340`）：通道级 mask 会破坏权重矩阵的主导奇异方向；RASP 把权重拆成低秩主成分与残差，只对残差施加 mask（W = Lr + Rr → Lr + RrM），近似误差由残差奇异值尾部界定，rank 成为显式旋钮。50% 等效稀疏度下生成分数比 GRIFFIN/WANDA/TEAL 分别高 7.33/7.93/2.10 分；配套的 sparse + low-rank 修正 kernel 在 H100 projection 基准上比稠密延迟低 40–46%。

## 二、推理框架

本期无新增 release：vLLM v0.35.0（12-08）、vLLM Ascend v0.30.0.post2（12-08，正文与已收录的 post1 相同）、SGLang v1.0.0（12-04）均已在往期报道；vLLM Blog 本期无新文章。

## 三、训练框架

Megatron-LM 本期无新增 release；`core_v0.20.1` 已于 12-07 收录。
