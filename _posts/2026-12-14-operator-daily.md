---
layout: post
title: "大模型技术日报 · 2026-12-14"
permalink: /operator-daily/2026-12-14/
date: 2026-12-14 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **算子内核**：arXiv 12-11 批次终于入库，关键词命中 56 篇（窗口内无截断），本期精选 11 篇。主线是「让 agent 把 kernel 写对又写快」：QiMeng-KernelAgent 用 PlanDSL + 形式化性能模型把 profile 症状映射成优化动作，KCert 在每个 pass 上做 Rocq 证明，OpenAssembler 直接绕开闭源 ptxas 生成 SASS；硬件侧 TAME 用闭式回归补偿近似乘法器误差，Metal 用 Ozaki-II 把 INT8 吞吐转成 FP64，RISC-V 增加 indexed-block 访存；推理侧 Treecode 多极展开、Downshift 动态 KV 精度、CASE 贡献感知跳专家各有 1.5× 量级收益。
- **推理框架**：vLLM Ascend 在 64-NPU Atlas 950 SuperPoD 上跑 DeepSeek-V4.1-Flash，DEP64 把每 NPU 输出吞吐从 EP8 的 3,409.63 提到 6,604.65 tok/s（+93.7%）；MegaMoE 走 W4A4（routed MXFP4 + shared MXFP8），Combine 用 URMA 直写目标 rank 并用 BF16 sentinel 判完成。
- **训练框架**：Megatron-LM 无新 release；与 RL 后训练权重同步相关的 Unison 来自 arXiv，按来源归入算子内核。

## 一、算子内核

本期无新 release：cudnn-frontend 只有 `v1.36.0.dev90798074`（12-14）与 `v1.36.0.dev90548146`（12-13）两个 nightly 构建（正文自述 *Not a supported release*），1.35.1 已在 12-12 收录；CUTLASS v4.9.0、TensorRT 11.5、NCCL、cuda-python、MatX v1.2.0 亦均为往期条目。

### arXiv

> 本期增量窗口为 submittedDate ≥ 12-11，返回 56 篇、与往期文章逐 id 比对无重复，全部为 12-11（周五）批次且未顶到 150 条上限；12-12 / 12-13 为周末，arXiv 无新批次。按算子与系统相关性精选 11 篇。

- **[QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](https://arxiv.org/abs/2612.18369)**（`2612.18369`）：现有 kernel agent 的瓶颈在于反馈—动作环断裂：profiler 只给执行症状，给不出到瓶颈与具体改法的因果映射，于是只能在巨大且耦合的 CUDA 空间里黑盒试错、烧 token。QiMeng-KernelAgent 上层用 PlanDSL 显式表达并行分解、数据流与流水结构，配形式化性能分析器确定性建模数据搬运、计算、资源利用与流水重叠，让 agent 诊断结构性瓶颈并迭代执行计划；下层把定稿的 PlanDSL 可靠下降为 CUDA 实现。FlashInferBench / KernelBench 在 A800 与 H100 上几何平均最高比专家库快 5.24×、比最强 kernel agent 快 2.64×，DSA kernel 任务上 token 消耗降 87.9% 且加速为最强基线的 1.62×。
- **[KCert: A Verified Optimizing Compiler for GPU Kernels](https://arxiv.org/abs/2612.18795)**（`2612.18795`）：agent 生成的 kernel 目前只靠采样输入上的数值测试验正确性，错误 kernel 经常能蒙混过关。KCert 是 MLIR-to-MLIR 的验证编译器：不受信任的 agent 只能组合已验证 pass，每个 pass 在 Rocq 里针对形式化 GPU 执行模型证明一次，适用性判断是毫秒级、不需要编译或运行；被接受的内核内存安全、无竞争，且对所有满足契约的输入逐位一致或落在已证明的误差界内。用 KernelBench 250 个 kernel 反向引导出 96 个验证 pass，生成内核相对 PyTorch Eager 最高 2.10×、相对 `torch.compile` 1.42×；把现有 agent 框架改为搜索 KCert 的 pass 调度后，25 个 held-out 任务全部通过正确性检查，LLM API 成本降 30–41%。
- **[OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution](https://arxiv.org/abs/2612.18701)**（`2612.18701`）：TorchInductor / Triton 都只发 PTX，寄存器分配、指令调度与机器码生成仍交给闭源 ptxas。OpenAssembler 是面向 SM80（A100）的开源原生编译器与运行时，把 ptxas、Triton、Inductor 与 cuBLAS 回退全部拿掉：执行的每条指令都由它生成、调度并编码成 128-bit SASS，拼进 donor ELF cubin 后做 ownership audit。没有厂商 ISA 文档，它靠 13,800 条指令记录（627 个模板）与 17,408 次位翻转变异黑盒恢复后端，测出标量定长流水延迟（42 个指令对 4/5/13 周期）、HMMA 吞吐、6 个仅硬件可见的并发与数值 hazard，以及 1,024/1,024 lane 的张量核名义指数累加模型；在此之上实现 Z3 证明的 32 位常量整除、压力感知寄存器分配与 spill、形状通用的 FP32 kernel，以及 42 条审计过的 FP16/BF16 张量 GEMM 流水策略（相对自身参考 1.033–2.460×），per-phase/whole-step CUDA-graph replay 把因果 decoder 小模型前向的 host enqueue 从 429 µs 压到 52 µs。
- **[TAME: Training-Free Approximate Multiplier Error Compensation for Transformer Accelerators](https://arxiv.org/abs/2612.18973)**（`2612.18973`）：近似乘法器能省面积与功耗，但误差在 transformer 各层累积；ViT 还能靠 AxM-aware 重训练找回精度，重训十亿参数 LLM 则代价过高。TAME 给每个近似 GEMM 输出加 scale 与 bias，用少量校准集做正则化闭式回归拟合，不算梯度、不改权重，是首个针对整数 AxM 的免训练补偿方法，也是首个能落到十亿参数 LLM 上的方案。ViT 上平均运行时间比 SOTA 重训练方法 TransAxx 快 11.1× 且平均精度略高；Llama-2-7B 在单张 RTX 4090 上 1.4 小时完成校准、几乎无损；对应 systolic-array core 的面积、延迟、功耗最多降 24.0% / 19.8% / 34.9%。
- **[Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788)**（`2612.18788`）：M5 Pro 的 CPU 有 255 GB/s 带宽，但 FP64 受算术限制——即使算上 SME 矩阵单元，建模上限也只有 1.68 TFLOPS，Accelerate 的 DGEMM 仅 0.52 TFLOPS。Metal 4 在 M5 GPU 上暴露的 Neural Accelerator 窄位宽吞吐远超位宽比例（INT8 60.4 TOPS，是 FP32 向量速率的 7.6×），作者用 Ozaki-II 把一次 FP64 矩阵乘拆成 s 个模两两互素整数的 INT8 乘，再做精确重构。开源库 Metal-Ozaki-FP64 在 s=16、order 8192 时 DGEMM 达 3.57 TFLOPS（理论上界 95%、Accelerate 的 6.9×、CPU FP64 上限的 2.1×）；因为模运算精确，可直接套 Strassen-Winograd / Smirnov，12k–16k 阶再快 13–19% 且输出逐位不变；三阶段稠密求解器在 16k 阶良态系统上 LU 9.1 TFLOPS、Cholesky 10.9 TFLOPS。
- **[Elements to Blocks: Extending RISC-V Vector Memory Operations for Efficient Indexed-Block Accesses](https://arxiv.org/abs/2612.18491)**（`2612.18491`）：indexed-block 访问（每个索引指向一段连续元素）出现在 LLM 的 contextual sparsity 与向量量化里，但 Arm SVE / AVX2 / RVV 的 element-wise indexed 指令吃不到块内连续性，indexed-segment 又对段长与寄存器布局限制过死。作者利用 RVV 可扩展性加入块长可配置的 indexed-block load/store：在索引位置与向量寄存器组的连续区段之间搬运整块，并实现块感知的向量访存单元。集成进两个开源 RVV 处理器（紧凑型与高性能型）后，代表性负载比用常规访存指令手写的优化 kernel 快 1.22–8.32×；TSMC 7nm 下向量单元面积只增 2.40%–3.96%、未引入新关键路径，能效提升 1.06–7.50×。
- **[Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs](https://arxiv.org/abs/2612.18616)**（`2612.18616`）：长上下文 decode 受 KV 带宽限制，算术强度被 GQA 的 4/7 卡在远低于计算拐点；稀疏 KV 直接淘汰 token，在 15–20% 预算以下会掉困惑度与保真度。BIRCH-TC 借 Barnes-Hut treecode 与 N 体多极展开，把硬淘汰换成 query 自适应的四级评估：精确 sinks/recent、精确 critical-leaf P2P、用 Stein 恒等式算的 rank-r 谱四极远场修正（M2P）、对可忽略簇做单极近似；并配套零填充 CSR-packed SoA 布局、5 个 CUDA-Graph 安全的融合 Triton kernel（64 宽 Tensor Core tile、零 host 同步），以及全 GPU 的 BIRCH 构建（2.53 µs/tok）。RTX 5090 上 kernel 达 1,760 GB/s（98.2% GDDR7 峰值），256k 上下文比 cuDNN SDPA 快 7.37×（未调优的 H100 NVL 上 1.93–2.00×）；端到端 1.45×，用 8.4%–8.6% 的 KV 字节（11.6–11.9× 压缩）仍保持 3/3 needle 命中，128k 散文上避免 +1.39 的困惑度崩塌。
- **[Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision](https://arxiv.org/abs/2612.18060)**（`2612.18060`）：现有引擎启动时固定 KV dtype，并为它特化 decode kernel 与 CUDA graph，突发流量把 KV cache 填满时只能抢占请求。Downshift 把 KV dtype 当作可对运行中请求切换的系统原语：nested INT8 格式在一个 decode step 内丢掉低位、就地释放显存块，混合精度 attention kernel 让整批继续跑在同一张 CUDA graph 下；压力缓解后新写 KV 页回到更高精度，可选用空闲算力做延迟验证。实现在 vLLM 0.26 上，五个模型、三种负载、RTX PRO 6000 / H100 / H200 上 SLO miss 率比静态 FP8 KV 降 54%、比 BF16 KV 降 89%；Qwen3-8B 的 agentic 负载在同等 host 内存预算下从 FP8 offload 的 27% 降到 1%。
- **[Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs](https://arxiv.org/abs/2612.18209)**（`2612.18209`）：固定 top-K 路由给每个 token 相同算力预算，但 K 往往过度供给，被选中的专家里有相当一部分对输出贡献可忽略；按 router gating 分数决定丢谁并不可靠，因为该分数是为负载均衡与稳定性优化的。CASE 改用「跳过该专家引起的输出边际变化」作为重要性，只在层输出附近做轻量局部近似来估计，只用前向中已有的量与专家评估的轻量 surrogate，额外开销约为 full-K 专家投影 FLOPs 的 2%，并实现为融合 Triton kernel。无需训练、校准或改模型，在 10 个数学/代码/推理 benchmark 上跳过 50% 的精确专家评估仍保留 99% 精度，端到端吞吐最高 1.5×。
- **[Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model](https://arxiv.org/abs/2612.17856)**（`2612.17856`）：Qwen4-35B-A3B 把 Gated DeltaNet 线性 attention、稀疏 attention、256 专家 MoE、20.5 GB n-gram embedding 表与内置 MTP head 放在一起，本文在单张 H100 NVL 上把 vLLM / SGLang / TokenSpeed / llama.cpp 的 MTP 开关、并发 1–64、最长 256K prompt 全部扫了一遍。n-gram 表放 host 时 GPU 只驻 39.7 GB 权重；vLLM + MTP 单用户 355 tok/s、64 并发 4,050 tok/s，MTP 在三个引擎上带来 15–88% 单用户提速（llama.cpp 无效），但高负载下对会话负载有利、对定长负载反而降吞吐，且 3 个 draft token 并不比 2 个快。KV 精度 NVFP4/FP8/BF16 只让 decode 吞吐差几个百分点，但 NVFP4 prefill 比 FP8 慢 5–9%、池子能装 2.1× 的 token 数；prefix caching 在 64 并发共享前缀负载上把吞吐抬到 2.5×；高并发时 GPU 撞 400 W 功耗墙，能量降到每百万输出 token 27 Wh。
- **[Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool](https://arxiv.org/abs/2612.18092)**（`2612.18092`）：RL 后训练每步更新后都要把权重送到 rollout worker，现有系统搬了读者不需要的字节、没变化的权重，以及原本已 offload 的字节。Unison 把权重同步当成共享问题：CXL 内存池里只留一份权重，同时充当 trainer 的 offload 层与权重共享层，trainer 原地更新，各 rollout worker 只读自己那一片 tensor 或只读变化元素，不需要建通信组或预先排传输计划。多节点真实 CXL 集群上，全量同步比 SOTA 快 4.0×（400 Gbps RDMA）/ 5.2×（200 Gbps RDMA），稀疏同步最高 7.8× / 109×。

## 二、推理框架

本期无新 release：vLLM v0.35.0（12-08）、vLLM Ascend v0.30.0.post2（12-08）、SGLang v1.0.0（12-04）均已在往期收录。

### vLLM Blog

- **[Serving DeepSeek-V4.1-Flash on Atlas 950 SuperPoD with vLLM Ascend](https://vllm.ai/blog/2026-12-14-atlas-950-superpod-deepseek-v41-flash)**：在 8 节点 64 NPU、DEP64（DP64 + EP64 + TP1）下测 DeepSeek-V4.1-Flash 的 128K/1K decode，384 个 routed expert 每 rank 一个副本、每 NPU 只放 7 个物理专家。32 请求/NPU 时 DEP64 达 6,604.65 tok/s/NPU，比 EP8 的 3,409.63 高 93.7%，平均 step 从 30.13 ms 降到 15.80 ms；EP16→EP64 的提速里 95% 来自 target MegaMoE（18.16 → 5.06 ms），其余部分稳定在约 8 ms。框架侧，attention metadata 按 KV cache group 共享并合并成两个 batched kernel、indexer metadata 在 decode graph 的另一条 stream 上提前准备，8 请求/DP rank 时 median decode step 降 20%、高吞吐场景每步省 400 µs 以上；把每 rank 的 EngineCore 与 worker 绑到 NUMA 本地 CPU 池（另给 ACL/release/runtime recycle 线程独立核）减少提交抖动；attention output projection 的 `wo_a`/`wo_b` 与 LM head 的词表维可按 DP 子组做 fine-grained TP，走 All-to-All / Reduce-Scatter / All-Gather。kernel 侧 MegaMoE 走 W4A4：MegaMHC 把归一化激活直接量化成 packed MXFP4 E2M1 写入通信 buffer，GMM1 在 Cube 核上跑 FP4×FP4，shared expert 保持 MXFP8（A8W8）；routed epilogue 在 Vector 核上完成 SwiGLU、乘路由权重并重量化成 MXFP4 喂给 GMM2，Combine 通过 UnifiedBus 上的 URMA 直写 token owner 的接收 buffer、绕过发送端 staging，接收侧用 BF16 sentinel 做 Data-as-Flag 判完成并双缓冲跟踪最多 16 个候选 token。同 batch 下 W4A4 相对 W4A8 的 MegaMoE 加速从 1.065×（batch 128）升到 1.276×（batch 1,024）。

## 三、训练框架

本期无新增：Megatron-LM `core_v0.20.1`（11-19）已在往期收录，此后无新 release。RL 后训练的权重同步系统 Unison（CXL 权重池统一 offload 与共享）来自 arXiv，按来源归入算子内核；NVIDIA Developer Blog 最近三条（12-08 GPU 节点健康检查、12-08 Amazon Ergo 编码 agent、12-11 零售 Nemotron 助手）均属运维或应用场景，不采。
