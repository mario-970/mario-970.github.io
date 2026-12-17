---
layout: post
title: "大模型技术日报 · 2026-12-17"
permalink: /operator-daily/2026-12-17/
date: 2026-12-17 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **算子内核**：arXiv 增量窗口返回 150 条（触及 `max_results` 上限，左端 12-14 截断部分为前一期已审阅条目），与前一期批次及往期日报按 id 去重后新增 71 篇（12-16 62 篇、12-15 新索引 9 篇），本期精选 11 篇。主线是低精度算术与 attention/serving 的协同设计：研究指出 OCP MX 规范里未定义的 MMA 累加微架构是同一模型在 Hopper 与 Blackwell 上推理结果不一致的唯一来源，并给出 vLLM 内 bit-accurate 仿真器；RetroInferV2 用二阶估计与 GPU 侧 CLOCK kernel 把稀疏注意力延迟最高砍 81.7%；PD Next 把统一 KV 池与 CUDA Graph 边界的专家抢占式共享拼成 P/D/F 联合调度。量化与硬件侧，GPTQ 校准前向因 cuDNN attention kernel 跨进程不可复现导致两次构建 224 个打包张量里 221 个不同；RISC-V 三值 SIMD 功能单元让 ggml 点积 kernel 在 FPGA 原型上相对标量快 10.58×。
- **推理框架**：本期无新 release（vLLM v0.35.0、vLLM Ascend v0.30.0.post2、SGLang v1.0.0 均已收录），RSS 亦无新条目（vLLM Blog 12-15/12-16 四篇已在前一期收录）。
- **训练框架**：Megatron-LM 无新 release，RSS 无新条目；arXiv 中低带宽流水线并行 GRPO 的通信压缩工作按来源归入算子内核。

## 一、算子内核

本期无新正式 release：窗口内新 tag 仅为 cudnn-frontend `v1.36.0.dev91467124`（12-16）与 `v1.36.0.dev91812789`（12-17），正文均自述为自动化 nightly build、不受支持，不计条目；CUTLASS 4.9.0、TensorRT 11.5、NCCL v2.32.7-1 / nccl4py v0.7.0、cuda-python v13.5.1、cuda-pathfinder v1.10.0、MatX v1.2.0 等均已在往期收录。

### arXiv

> 本期增量窗口为 submittedDate ≥ 12-14（脚本自动回看 2 天），返回 150 条、触到 `max_results` 上限；12-16 共 62 条、12-15 共 63 条均完整返回，左端被截断的 12-14 条目前一期已审阅。与前一期抓取批次及往期日报按 id 归一化（去除版本后缀）比对后新增 71 篇（12-16 62 篇、12-15 新索引 9 篇），均未在往期日报收录。按算子、量化精度、推理系统与训练通信相关性精选 11 篇。

- **[Exploring Hardware Support for Ternary LLMs in CPUs](https://arxiv.org/abs/2612.25365)**（`2612.25365`）：在开源顺序执行的 Rocket RISC-V 核上加入轻量功能单元，用自定义指令对打包的三值权重做单周期 SIMD 点积，打通 Chisel RTL 到 bitnet.cpp / llama.cpp 的整条栈。FPGA 原型上 ggml 三值点积 kernel（`ggml_vec_dot_i2_i8_s`）相对标量基线提速 10.58×，仅增加 1.25% LUT，优于 Saturn 向量单元三种配置；llama-cli 跑 1B 模型单线程 3.24×、四线程 2.70×，profiling 显示三值点积只剩 5% 时间、瓶颈转到未量化的 FP16 层。
- **[SafeServe: Securing LLM Agents via Introspective Serving](https://arxiv.org/abs/2612.25579)**（`2612.25579`）：现代推理引擎的静态 CUDA Graph 与融合 attention kernel 会丢弃中间状态，SafeServe 把 hidden state 和页级 attention 暴露成推理运行时的一等信号：在静态 CUDA Graph 内跑 role-scoped probe，并在融合 dense / sparse attention kernel 内以逐位一致输出捕获页级 attention，再与 KV 前缀块一起跨轮缓存。在 vLLM 与稀疏注意力引擎 BigRabbit 上实现间接 prompt injection 防火墙，27B / 125B 模型把 Agent Security Bench 攻击成功率从 82.5% / 43.1% 降到 6.3% / 5.0%，正常请求误拦 ≤1.4%、顺序延迟 1.05×，32K 上下文下复用 86% KV 块使恢复快 3.7×，负载下保留 94%--98% 峰值吞吐。
- **[Learned Rotations for Low-Bandwidth Pipeline-Parallel GRPO](https://arxiv.org/abs/2612.25732)**（`2612.25732`）：在线 RL 让策略自己生成训练数据，流水线并行 GRPO 在低带宽链路上压缩激活与激活梯度的难点是激进压缩会毁掉 rollout 质量。作者学习正交编码基，把激活能量集中到高精度坐标，并以保持下一 token 预测为目标精修基；11.46× 载荷压缩下首次策略更新前产生的有效 reward 组是原基的 9 倍。4 个模拟流水级、Qwen2.5-Math-1.5B、300 步实验 MATH-500 avg@8 达 62.4%（原基 21.2%，不压缩 63.0%），在模拟 20 Mbit/s 链路上端到端 rollout 与训练前反向提速 2.81×。
- **[OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones](https://arxiv.org/abs/2612.25785)**（`2612.25785`）：把块扩散投机解码的提议流与冻结自回归主干解耦：给主干只加 <0.3% 参数的全深度双向 adapter（只读已提交状态、不写回）和轻量循环采样器（块内耦合 token），主干仍精确验证每个草拟 token 并兼任 teacher，训练只需 prompt 数小时。Qwen3.6 上性价比不足、弱于 AR；Qwen4 上实现 2.0× AR 解码（端到端 1.1×--1.9×），且无需重训即可迁移到视觉与 4-bit 量化主干。
- **[RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution](https://arxiv.org/abs/2612.25912)**（`2612.25912`）：针对 RetroInfer 的一阶 cluster 注意力估计误差，用 Taylor 展开分析残差并借助对角 cluster 方差做二阶修正，不额外取 token 即可提升估计精度。系统侧引入 GPU 侧并行 CLOCK kernel 加速缓存管理最高 7.3× 并支持全路径 CUDA Graph 捕获，融合稀疏 attention kernel 减少冗余 HBM 访问、把 attention 延迟最多降 81.7%。RULER / LongBench 上与 full attention 精度差距分别缩小 30% / 80% 以上，峰值吞吐较 RetroInfer 最高 +67%。
- **[PixVerse-Omni: Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation](https://arxiv.org/abs/2612.25958)**（`2612.25958`）：单主干原生支持 90 秒 2K 视频生成与多模态编辑；面向超百万 token 时空上下文，Flow-Adaptive Sparse Attention 控制 token 间信息交换、Pix-MoE 按视觉 token 选专家，注意力稀疏度最高 99%。推理栈与模型协同设计：硬件原生稀疏 kernel、统计校准的 NVFP4 专家执行与重叠式序列并行，使服务算力成本相对全精度基线降低约 60%。
- **[LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models](https://arxiv.org/abs/2612.26350)**（`2612.26350`）：针对循环 Transformer，只在临时噪声位置施加训练好的低秩 adapter，让目标模型自身较浅的循环并行预测多个未来 token，形成自投机解码；后缀重复时直接从请求历史复制续写，冻结目标模型以全深度统一验证两类草稿。Ouro-1.4B 上浅层 drafter 在首个预测之后的 7 个额外 token 中平均正确预测 4.56 个；五个模型、五个 benchmark 上相对贪心自回归几何平均 5.56×--13.24×，相对双提议 LoopSpec 为 2.03×--2.51×。
- **[PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving](https://arxiv.org/abs/2612.26609)**（`2612.26609`）：长上下文多轮 agentic 负载下 MoE 权重与持久 KV cache 争抢 HBM，作者给出容量反转判据、Gamma-Poisson 路由专家 Roofline 与 P/D/F 耦合稳态模型指导调度。系统包含跨全部 attention / FFN GPU 的全局统一 KV 池（稀疏访问，可选独占 host DRAM 层），以及在 CUDA Graph 边界通过 tile-yielding prefill、双门 lookahead、双 microbatch prefill 与 `cudaStreamGraphTailLaunch` 实现协议级抢占式专家共享，不改 MoE 库。8 卡 NVLink 上 744B GLM-5.3 NVFP4 在 KV 受限场景较最强 cache-aware 1P1D 基线上 AgentX 1.73×，1.6T DeepSeek-V4-Pro NVFP4 在权重受限场景较 DP8+EP8 最高 5.77×（C=112、TPOT ≤20 ms）。
- **[The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization](https://arxiv.org/abs/2612.26652)**（`2612.26652`）：权重仅量化 PTQ 通常被视为从基座模型、校准数据、超参到 checkpoint 的确定性映射，但 Llama-3.1-8B-Instruct 的 GPTQ W4A16 在默认 PyTorch SDPA 分发下，变长校准样本会选中跨进程非逐位可复现的 cuDNN attention kernel。两次构建在 224 个打包张量中有 221 个不同；六次固定顺序重建在 130K 单针检索上跨度 0.20--0.80，而 32 文档 PPL 只差 0.012。作者提出把校准执行路径、后端与校准流一并当作 artifact 配方，并给出角色路由混合方案 RRF-GPTQ。
- **[Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps](https://arxiv.org/abs/2612.26952)**（`2612.26952`）：同一 LLM 用相同 OCP MX 量化格式，在 Hopper 与 Blackwell 上推理结果不同，跨架构仿真证明唯一来源是 MX 规范中留给实现定义的 MMA 累加微架构。作者构建 bit-accurate 的 CUDA core 上 MMA 仿真框架并直接接入 vLLM，可复现原生执行的逐位 log-probability；扫 FP8 / MXFP4 / NVFP4 的累加设计空间发现 iso-accuracy 阈值远低于商用部署精度，满足该阈值的 Pareto 配置面积低 18.6%--20.4%、能耗低 16.3%--16.7%，并据此呼吁在 OCP MX 规范中标准化 MMA 累加语义。
- **[ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs](https://arxiv.org/abs/2612.27039)**（`2612.27039`）：MoE 推理中专家权重加载是瓶颈，ExpertFetch 在 GPU L2 旁加入自治缓存单元协调专家预测、预取与驻留管理：紧凑神经预测器预测未来专家选择并通过近存计算在线适配，预取控制器限制预取流量对计算 kernel 访存的干扰，kernel 元数据保证权重驻留到 kernel 完成并在结束后回收缓存空间。基于真实 BurstGPT 负载的 trace 仿真把平均 TTFT / TPOT / 端到端时延分别降低 29.4% / 40.2% / 37.5%。

## 二、推理框架

本期无新增：vLLM `v0.35.0`（12-08）、vLLM Ascend `v0.30.0.post2`（12-08）、SGLang `v1.0.0`（12-04）均已在往期收录；vLLM Blog 最新四篇（12-15、12-16）已在前一期收录，本期 RSS 无新条目。

## 三、训练框架

本期无新增：Megatron-LM `core_v0.20.1`（11-19）已在往期收录，此后无新 release；RSS 无新条目。arXiv 中与训练直接相关的工作（低带宽流水线并行 GRPO 的通信压缩）按来源统一归入算子内核。
