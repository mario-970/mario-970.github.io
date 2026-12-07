---
layout: post
title: "大模型技术日报 · 2026-11-30"
permalink: /operator-daily/2026-11-30/
date: 2026-11-30 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：CUDA 开源仓 Release Notes（算子）、芯片动态、arXiv 算子内核论文。

## TL;DR

- **低比特的「正确性」与「可切换性」成为主线**：MXFP8 因果注意力把量化 scale 从跨 token 收到 token-local 并折叠进注意力权重，全序列 vs 前缀的下一个 token 分歧率从 **0.416% 降到 0.021%**（BF16 参考 0.015%）；QuoRem 用商-余数分解让一个 checkpoint 同时跑 W8A8 / W4A4，显存比双模型减半、4-bit 下最高 **2.18×** 加速。
- **融合细节决定低精度 kernel 的实际收益**：Diff4Diff 用固定 **2×2** 变换把 CFG 两分支的均值/差值送进 W4A4 量化器，fused kernel 端到端开销 **<0.3%**；Grouped Hadamard 把 64 通道分组旋转塞进 fc1 kernel，SAM2.1 INT4 引擎比 TensorRT FP16 快 **1.78–2.78×**。
- **推理引擎与状态压缩继续朝「少启动、少搬运」走**：Parakeet TDT 用行打包 FP8 + persistent megakernel 在 H100 上做到 TensorRT 基线的 **14×** 吞吐、每音频秒 GPU 能耗降 **8.9×**；WEAVE 把线性注意力的循环状态按原生更新压缩 **4.26×**，接入 vLLM 后 TTFT 最高降 **6.96×**。

## 一、CUDA 开源仓 Release Notes（算子）

> 本期无新条目。窗口内唯一的新发布是 cuDNN Frontend 的 nightly 自构建 `v1.34.0.dev86552867`（11-30 14:23 UTC），正文自述 *Automated nightly build from NVIDIA-internal CI. Not a supported release.*，按既有口径不计入（`dev86301545`、`dev86094694` 已在前几期注记）。CUTLASS `v4.9.0dev`、NCCL `v2.32.7-1` / `v2.32.6-1`、TensorRT 11.5、cuda-python v12.9.11、cuda-core-v1.3.1、cuda-pathfinder-v1.9.1、cuda-quantum 0.17.0 均为往期已报道。

## 二、芯片动态

> 本期无新条目。RSS 仍只有 2 条：11-25 的 NVFP4 注意力寄存器回收与 11-23 的 DuckDB Sirius Core 扩展，均已在 11-26 期收录或按「非算子内核」口径丢弃。

## 三、arXiv 论文（算子内核）

> 本期增量窗口覆盖 11-26～11-30，返回 **102 条**：11-26 提交 **53 条**、11-27 提交 **49 条**，最新一条为 `2026-11-27T18:59Z`，正好卡在 arXiv 当日 14:00 ET 公告截止，因此这两天是完整的。11-27、11-28、11-29 三期因索引停在 11-25 连续跳过，这 102 条与 11-26 期快照逐 id 比对**均为新增**（11-26 期已预告 11-26 投稿尚未入库）。条目数未顶到 `max_results=150`，不存在左端截断；11-28/29 为周末投稿、11-30 当日投稿尚未进入索引，留待下期补录。按算子开发相关性精选 9 篇。

- **[A Masked Future Is Not a Hidden Future: Keeping MXFP8 Attention Causal](http://arxiv.org/abs/2611.36044v1)**（`2611.36044`，cs.LG/cs.AI，11-26）：Transformer Engine 现有的 MXFP8 注意力在 value block 内跨 token 共享量化 scale，被 mask 的未来 token 会改变更早 value 的舍入方式，从而破坏因果性——作者在已发布模型上复现了该依赖，Qwen3-4B-Base 32K 下全序列与前缀对下一个 token 的最大概率分歧达 **0.416%**。新 kernel 在同时含可见/未来 token 的 value block 内改用 **token-local scale**，并把 scale 折叠进对应注意力权重，两个前向矩阵乘仍走原生 MXFP8；训练侧配因果化的反量化输入 backward，推理侧支持 MXFP8 KV cache。32K 上分歧率降到 **0.021%**（BF16 为 0.015%），Qwen3-4B 端到端训练吞吐 **+4.9%**、峰值显存 **-5.2%**；单请求解码在 4K–32K 比 vLLM 的 FP8 注意力 + FP8 KV 快 **3.8–9.9%**（14B 上大致持平）。
- **[QuoRem: One Quotient-Remainder Parent for Temporal Precision Switching in Diffusion Transformers](http://arxiv.org/abs/2611.36084v1)**（`2611.36084`，cs.CV，11-26）：DiT 每步要处理上千 image token，静态 W8A8 加速有上限、静态 W4A4 掉画质，按步在两者间切换又得在显存里放两份模型。QuoRem 用**偏移商-余数分解**把每个 8-bit 权无损拆成近似无偏的 4-bit 商平面 Q 与 4-bit 余平面 R，单个 checkpoint 只占 **1.00 B/weight** 即可同时跑 W8A8 与无 adapter 的 W4A4；4-bit 步先减 token 共享均值再量化，复原时用一次跨 (Q,R) 的向量-矩阵乘完成，不需要低秩分支。Waterline profiler 用一次前向建模早期布局漂移与后期细节损失来统一单次/多段切换调度，PlaneFold 只在切换点就地折叠权重平面。四个 DiT backbone 上显存比双 checkpoint 基线**减半**，4-bit 半步数下相对 BF16 最高 **2.18×** 加速，速度-保真 Pareto 前沿最优。
- **[Localizing and Fixing the Instability of Hadamard Rotations on 4-bit Vision Transformers](http://arxiv.org/abs/2611.37100v1)**（`2611.37100`，cs.CV，11-27）：Hadamard 旋转让 W4A4 在 LLM 上可用，但在 DINOv3 一类 ViT 上无符号 Hadamard 会明显掉点。作者定位到 fc2 输入的 GELU 输出：其通道均值不抵消，整宽 Hadamard 会把每个 token 的通道和收进同一个坐标，而该坐标决定了量化范围（GELU/ReLU LLM 同样存在，SwiGLU 没有）。**Grouped Hadamard（GH）**改为按 **64 通道**分组旋转以限住该坐标，并直接融进产生其输入的 fc1 kernel，额外开销仅 **0.7–2.3%** encoder 延迟；插在四种 PTQ 量化器前，ImageNet 上 **28 个 method-model 组合全部提升**。基于 GH 加两项冻结权重校正的 SAM2.1 INT4 引擎相对浮点最多掉 **0.4 mIoU**，比同引擎 W8A8 路径快 **1.12–1.27×**、比 TensorRT FP16 快 **1.78–2.78×**。代码：`github.com/kohillyang/SGHAQuant`。
- **[Diff4Diff: Differential Activation Quantization for Diffusion Transformers](http://arxiv.org/abs/2611.36272v1)**（`2611.36272`，cs.CV/cs.LG，11-26）：CFG 把条件/无条件两分支相减后再按 guidance scale 放大，而现有量化器对两分支独立量化，误差在相减前就进入并被放大。D4D 在 linear projection 周围做一次固定的 **2×2** 正向/逆向变换，把成对激活映射到**均值与差值**再量化，精确算术下不改变全精度投影；无需训练、校准数据或统计量，与量化器无关，也不需要高精度校正通路。配合现有 W4A4 量化器，图像/视频/3D 表面法线的 LPIPS 分别最多降 **11.3% / 29.6% / 52.8%**；fused kernel 在 W4A4 图像与视频流水线里端到端延迟开销 **<0.3%**。代码：`github.com/huawei-csl/MACaQ`。
- **[Accelerating Token-and-Duration Transducer ASR Inference: A Production Case Study of Parakeet TDT 0.6B](http://arxiv.org/abs/2611.36848v1)**（`2611.36848`，cs.PF/cs.DC/cs.LG，11-27）：TDT 模型的模型级效率要落到 GPU serving，需要按 encoder / decoder 分别设计执行策略。该引擎在 **H100** 上组合**行打包 FP8** 编码、shape-specialized fusion，以及 **persistent megakernel** 解码——每步不再重新 launch kernel、也不做 host 同步；同时把前端处理与编码重叠，并用 accuracy-gated frame merging、序列长度还原与选择性剪枝，全程不做端到端微调。batch 1024 条语音时每秒转写 **50,058 秒**音频，为所测 TensorRT 基线的 **14×**，WER 更低，每音频秒 GPU 能耗降 **8.9×**。
- **[WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs](http://arxiv.org/abs/2611.36893v1)**（`2611.36893`，cs.AI/cs.LG，11-27）：混合线性注意力用固定大小的循环状态替代大部分 KV cache，但 agent serving 要为多轮/多分支前缀复用保留大量状态 checkpoint，显存压力与重算成本都很高。WEAVE 是免训练方法：以**共享锚点残差**表示状态变化，直接沿模型原生更新做**递推驱动编码**从 anchor 构造压缩表示，并周期性 compaction；配套 **fused GPU kernel** 支持在线 serving。在 Qwen3.5-35B-A3B 与 Kimi-Linear-48B 上把循环 checkpoint 压缩至多 **4.26×**，六个基准上质量不降且全面优于 INT8/INT4 量化；接入 vLLM 原生 prefix-cache 路径后减少前缀驱逐与重算，内存压力下 TTFT 最多降 **6.96×**、SLO 内 token goodput 提升 **3.14×**。
- **[RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architectures](http://arxiv.org/abs/2611.37751v1)**（`2611.37751`，cs.LG，11-27）：约 2-bit 的推理 MoE 在长程推理上崩溃，作者归因于**不会停**而非知识丢失：只要模型吐出 `</think>`，答案准确率就接近全精度，GPTQ 最高 **47%** 的剩余错误来自永不闭合的推理链。终止决策集中在大约 **2%** 的 routed expert 上，而标准敏感度指标基本忽略它们。RTAQ 三步：为每个 expert、每个位宽构造激活加权、DP 最优的标量码本；按终止感知做位分配——终止 expert 在预算内固定更高精度，其余用背包优化；再用 GPTQ 式误差补偿重分配码字并重缩放 expert 输出（每 expert 不到 1 秒）。routed expert 平均 **2.0 bit** 时，AIME 等长推理基准保留全精度 **94–98%**，单卡上 expert 权重显存缩小 **6.3×**、解码吞吐约为 BF16 的 **2×**。
- **[Stiefel-Projected 4D Tucker Fast-Weight Memory: Zero-SVD Cubic-Kernel Linear Attention, Exact Subspace Unlearning and O(1) Multi-Hop Retrieval](http://arxiv.org/abs/2611.36196v1)**（`2611.36196`，cs.LG，11-26）：线性注意力/DeltaNet 把历史压进固定 2D 矩阵状态，一阶点积核在相关嵌入上超过 O(d) 条后会出现干扰串扰与容量塌陷。作者把循环状态升为**非对称四阶 Tucker core**，用正交 Stiefel 框架投影，并证明环境中的四阶外积更新可无损映入射影核心（零 SVD 截断），因此并行双形式训练只需算 **degree-3 乘积核** `((Q2K2ᵀ)*(Q3K3ᵀ)*(Q4K4ᵀ)*M)V1` 而**不需物化 4D core**，与 O(1) 递推推理的数值差仅 `2.29e-6`。250 KiB 的 core（64k floats，比 256×256 2D 矩阵还小）在 1024 条相关 needle 上 Recall@1 达 **98.6%**，2D DeltaNet 此时为 **0.0%**；TinyStories 4 层 Transformer 上 PPL **111.78**，优于 2D 线性注意力的 116.76。
- **[NibbleFlow: Sign-Exponent-Mantissa Refinement for 4-Bit Optical Flow](http://arxiv.org/abs/2611.35978v1)**（`2611.35978`，cs.CV/cs.RO，11-26）：小型机器人/电池设备的边缘加速器只执行静态整数图，权重常只有 4 bit，而迭代式光流网络依赖步长差异超过 100 倍的更新，update block 的线性输出把更新表示成定点数，权重舍入误差会对每个更新施加同样大小的扰动并随迭代累积。SEM 输出层改为用 **Sign-Exponent-Mantissa** 预测每次光流更新，使舍入误差只按更新幅度成比例扰动、输出有界且易量化；只替换 RAFT-small、RAPIDFlow 的输出层即可保持浮点精度并消除 **86%** 的 4-bit 权重误差。NibbleFlow 仅 **0.51M** 参数，在 Hailo-8 上大部分权重 4 bit，相对浮点版 EPE 损失 **<1 像素**，Sintel 误差比最好的可部署基线低 **45%**，参数少 **5.4×**。
