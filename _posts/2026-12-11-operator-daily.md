---
layout: post
title: "大模型技术日报 · 2026-12-11"
permalink: /operator-daily/2026-12-11/
date: 2026-12-11 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **算子内核**：MatX v1.2.0 加入批量信号处理流、per-matrix solver 状态与 `mdspan` 零拷贝视图；arXiv 以 12-10 批次 73 篇 v1 为主（精选 11 篇），另补回 12-09 新索引的 4 篇 KV/部署论文。主线是 MoE 推理的并行与调度（DualCol TP、GC-ECO、APRO-MoE）、KV 压缩与分层放置（Healing 的 27× 跨层共享、SuBitKV、Trans-KV、SparseHBF）以及 mega kernel 与稀疏 attention（FuseFlow、Frame Attention、Tree-MSA、CanonSparse）。
- **推理框架**：vLLM Blog 12-10 两篇。Kimi K3.1 Pro 在 Vera Rubin NVL72 上靠分阶段并行（DEP+DWDP、DPLB、HBM KV pool）与 Rubin 专用 kernel，拿到 GB300 每 GPU 最高 8.08× 吞吐；ZAYA1.5-8B-Diffusion 用单次前向自投机解码，在同一个 forward 里验证当前 draft 并起草下一批，GB300 单卡吞吐 2.2×。
- **训练框架**：Megatron-LM 本期无新增 release；Tree-MSA、CanonSparse、CoRoll 等训练侧工作按来源归入算子内核。

## 一、算子内核

本期新 release 只有 MatX v1.2.0；cudnn-frontend 在 12-10、12-11 的两笔 `v1.36.0.dev*` 仍是 nightly 构建（正文自述 *Not a supported release*），不计条目。CUTLASS v4.9.0、cuda.coop.cutlass 0.1.0、TensorRT 11.5、NCCL v2.32.7-1 / nccl4py v0.7.0、cuda-python v13.5.1、cuDNN Frontend v1.35.0 均已在往期收录，NVIDIA Developer Blog 12-08 之后无新文章。

### MatX

- **v1.2.0** — [Release notes](https://github.com/NVIDIA/MatX/releases/tag/v1.2.0)：`make_conv1d_stream` / `make_resample_poly_stream` / `make_channelize_poly_stream` 接受前导 batch 维，一批信号共享同一滤波器、一次 transform 调用处理整批；新增 `make_solver_status()` 可捕获 QR / Cholesky / LU / 特征分解 / SVD / 求逆 / 稠密求解的 LAPACK 或 CUDA solver `info`，可在 device 上与求解输出同队列写入，代价是该次调用失去 JIT 融合。`make_tensor()` 可零拷贝包装 `cuda::std::mdspan` / `std::mdspan` 并保留右/左/跨步布局；`einsum` 支持省略 `->` 与省略号批量下标；另修复递归滤波的状态传播、cuFFT 按流使用 workspace 与 plan 复用时形状校验、共轭操作数 `matmul()`、非尾维 `softmax()`、FP16/BF16 复数运算等问题。

### arXiv

> 本期增量以 `fetch_state` 的 12-10 为基准，查询 submittedDate ≥ 12-08；150 条上限在 12-09 批次左端截断，故 12-10 批次是完整的（73 篇 v1，逐 id 与往期文章比对无重复），12-09 侧则用上一期抓取（69 条）逐 id 比对，找出 9 篇新索引的 v1，其中 4 篇与算子/部署相关（`2612.15818`、`2612.15740`、`2612.15731`、`2612.15728`），已并入本期。12-11 提交的论文尚未被索引。按算子相关性精选 15 篇。

- **[Dual-Column Tensor Parallelism for MoE Inference](https://arxiv.org/abs/2612.16928)**（`2612.16928`）：MoE 层多卡部署通常按 batch 大小在 TP 与 EP 之间二选一，各自在 GEMM 效率、负载均衡、通信重叠上取舍。DualCol TP 把 up/down 投影都沿输出（列）维切分，保住两个投影的完整收缩维以维持 GEMM 效率，把通信放在可与计算重叠的位置且天然负载均衡；HY4 配置（FP4 权重与激活）下 decode 阶段 MoE 层比参考 EP 快 1.4×、比经典 TP 快 2.0×，端到端 decode 吞吐比 EP 基线高 1.11×。
- **[Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention](https://arxiv.org/abs/2612.16864)**（`2612.16864`）：agent RL 的多轮轨迹常从共享历史分叉，把前缀树展平成训练 batch 会破坏 context parallelism 与 block-sparse kernel 依赖的连续因果结构。Tree-MSA 把 block 对齐的前缀树打包成自包含定容输入，用单次前向+反向恢复逐调用 loss 与等价梯度，执行前派生分支可见性 mask 以均衡 indexer 扫描负载，并预编译 indexer tile mask、把选中 block 直接交给现有稀疏 attention kernel；192K 上下文的 MiniMax-M3.1 agent RL 训练阶段加速 1.31×（单步最高 1.77×），MiniMax-M4 1M 上下文每步 1.4–2.5×，prefix sharing 减少 25–83% 训练 token。
- **[Accurate Rounding Needn't Be Slow: FastRound for Post-Training Quantization of Vision Transformers](https://arxiv.org/abs/2612.16476)**（`2612.16476`）：AdaRound 式 rounding 优化在 ViT 低比特 PTQ 中每模型要 52–282 分钟。FastRound 用 sign-based rounding 把迭代数降 20×，配 Absorption-Aware Rank-1 Scale Learning 把逐元素权重 scale 因子化成输入/输出通道因子（输入侧吸收进激活以保住 INT-GEMM）；针对 INT-GEMM 旁的访存瓶颈另写 4-bit GEMM kernel，融合 epilogue 并在 shared memory 内广播 scale；接入六个重构框架后重构加速 13.5–21.3×（ImageNet）/6.8–18.9×（COCO），kernel 本身比 FP32 推理快 7.64×。
- **[GC-ECO: Breaking the Latency Wall in Large-Scale MoE Decoding](https://arxiv.org/abs/2612.16465)**（`2612.16465`）：EP MoE decode 受 HBM 权重读取与最慢 GPU 的流水停顿双重限制——MegaMoE 让通信与 GEMM 共享 SM 会压低 HBM 带宽，EPLB 复制热专家则多读权重并填充固定硬件 tile。GC-ECO 在 GC-MoE 的空间 SM 分区上用专用通信 SM 消除 dispatch 停顿、不占关键路径，把三步握手换成先广播紧凑路由、再按需拉激活的两步 push-then-pull，并在计算 SM 跑共享专家与单副本专家的同时由通信 SM 在线把多副本专家 token 打包成整 tile、空余副本留空；8–32 张 GB200 上 MoE 层延迟最多降 29.1%，32 卡 SGLang 实服务 TPOT 降 10.8–11.7%（32K 上下文，516.7k tok/s）。
- **[FuseFlow: Mega Kernel system for General and Efficient Computation and Communication Overlapping](https://arxiv.org/abs/2612.16414)**（`2612.16414`）：TP 即使走 NVLink 也有最高 20% 通信开销，现有分解/融合方案只把单个通信算子与相邻 GEMM 配对，GEMM 较短或被 topk 等算子隔断时通信就暴露，归一化也仍在关键路径上。FuseFlow 用单个 mega kernel 联合融合 GEMM、通信与归一化（把归一化塞进 AllReduce），以 producer-consumer 流水加 rank 交织 swizzle、chunk 级通信解决 GEMM 与归一化的粒度不匹配，并用 kernel 时长模拟器在 O(s) 内剪枝搜索空间选配置；端到端吞吐最高 1.31×，重叠本身带来最高 1.84× 加速。
- **[CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training](https://arxiv.org/abs/2612.16393)**（`2612.16393`）：异步 RL 中旧策略的长尾轨迹仍在解码，而服务引擎把 rollout 实例绑定单一策略版本，新版本请求填不进这些空 batch 槽，只能中断轨迹重建 KV 或按版本隔离实例。CoRoll 注意到连续 RL 策略的 BF16 权重差异不足 1%：每个实例以最老在用策略为 dense anchor、按版本链稀疏 BF16 增量精确重建，stage-aware kernel 在 prefill 时原地打补丁、把稀疏重建融进 shared-memory decode GEMM 以跨版本共享 anchor tile 读取，配 version-aware 调度合并掉队请求并迁移 KV cache；2B–8B 模型、8–64 GPU 上吞吐比 Laminar / PSRL 高 2.90× / 2.53×，达到 partial rollout 峰值 reward 少用 24% 墙钟时间。
- **[Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches](https://arxiv.org/abs/2612.16389)**（`2612.16389`）：先压缩文档 KV、之后再提问的场景必须保留所有位置，不能按已知相关性淘汰。Trans-KV 是保留全位置的流式量化器：blockwise K/V 对齐筛选候选表示，已观测前缀 query 指导 key 通道与 value 位置间的比特分配、无需外部校准；标称 384 B/token/KV head 下 attention 输出 NMSE 相对 2-bit KIVI 基线降 64.8%（dense）/81.2%（稀疏 MoE），16K 以内 448 B 配置在 0.02 非劣界内对齐 BF16，128K 时只占 BF16 逻辑 KV 存储的 19.6–27.6%；代价是未融合的 decoder 单请求比 BF16 慢。
- **[Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion](https://arxiv.org/abs/2612.16349)**（`2612.16349`）：视频 DiT 的稀疏 attention 把未选 block 直接丢弃或按当前 query/key 近似。Frame Attention 把 attention 看作区域输出的混合，利用「逐 key frame 归一化后，每个 head 的空间 attention 分布跨帧、跨输入复现」的规律，离线校准 per-head 模板（条件 KL 比均匀模式低 66.3%），对路由 block 精确计算、其余 block 用模板按 pooled query/key 估计的 attention 质量加权重建；Wan2.1-1.3B、LTX-Video 与 33B 的 MiniMax-H3 上仅约 10% 精确 attention 即最接近 dense 且 VBench 最高，比 FlashAttention 快 5.3×、端到端 1.7×。
- **[ASIQ: Adaptive-Scale Integer Quantization and FeFET-RRAM Computing-in-Memory Co-Design for Accurate Low-Bit Transformer Inference](https://arxiv.org/abs/2612.16186)**（`2612.16186`）：模拟存内计算用阵列级低比特统一量化时，稀疏权重离群值会挤占密集小权重可用的分辨率，而提高整数位宽又要求更精细的 RRAM 电导或更多 bit-sliced 单元。ASIQ 用低比特整数尾数加离散自适应 scale，1FeFET-1RRAM 单元把 scale 存进 FeFET 阈值态、尾数存 RRAM 电导，配阈值选择性累积读出与局部移位累加支持阵列内 per-weight scale；5-bit 权重预算下 L2 量化误差比 INT5 低 24.5%（ViT-Base）/28.4%（Qwen2.5-7B），Qwen3-8B 的 C4 困惑度从 16.09 降到 13.38。
- **[APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving](https://arxiv.org/abs/2612.16084)**（`2612.16084`）：专家权重超出 CPU+GPU 内存时，统一降精度掉质量，按需整专家从 SSD 加载又会在 prefill 与并发 decode 卡住。APRO-MoE 用嵌套权重表示：每个专家在内存保留可执行的低精度 base，只有精度升级才读 SSD 且只取缺失的 refinement 数据；策略按累计 gating 权重与近期路由历史挑升级对象、并让高频专家在 GPU 上优先，CPU/GPU kernel 直接跑嵌套表示，小 batch 提高并行、大 batch 跨 token 复用重建权重；Qwen3.5-122B-A10B / 397B-A17B 上 prefill 吞吐 10.0–20.9×、单请求 decode 2.1–2.6×，16 并发聚合吞吐 19.75× / 9.86×，MMLU/HellaSwag 与统一高精度差 0.3 个百分点以内。
- **[CanonSparse: Replaying Sparse Computation Patterns for Efficient Long-Context Reinforcement Learning](https://arxiv.org/abs/2612.16055)**（`2612.16055`）：长上下文 RL 中稀疏 attention 的选择与 expert 路由在 rollout 与 training 阶段之间高度相似，可以回放。CanonSparse 用回放做三件事：以 rollout group 内历史选择指导 index key 压缩与无损剪枝；把稀疏 attention 选择从 rollout 回放到 training，消掉重复的 index 计算；按回放结果做 token 与 expert 联合放置以降低 MoE 执行成本；DeepSeek-V3.2 与 MiniMax-M3 上端到端最高 2.64× 加速。
- **[Healing Unlocks Deep Cross-Layer KV Cache Compression](https://arxiv.org/abs/2612.15818)**（`2612.15818`）：跨层共享紧凑表示的 KV 压缩此前只报到 20×（不淘汰 token）。Healing 每 16 个连续层只存一个每 token 的紧凑隐向量，用轻量线性 encoder/decoder 现场重建各层 K/V，推理时从不物化完整 cache；映射在冻结模型权重下用精确 cache 的 logits 与 hidden states 蒸馏离线训练。LongBench 上三个模型 27× 压缩保留 97.7%、47× 保留 96.9%，长上下文模型在 1M/2M token 检索上无可见损失；代价是生成慢 1.6–2.3×，30× 以上多文档检索掉 3–14 分。
- **[SuBitKV: Sub-Bit KV Cache Compression for Autoregressive Video Generation](https://arxiv.org/abs/2612.15740)**（`2612.15740`）：自回归视频生成的 KV cache 随帧数增长，整份丢帧或降精度会损伤外观、结构与运动的时序一致性。SuBitKV 无需训练即可做到每个原始 KV 元素不足 1 bit：用残差向量量化把每个 key/value 向量的元素联合编码成少量索引，构成持久低内存 base，再在显存预算内给 KV 额外分配比特以提升重建保真，cache 变长时逐步收回额外比特；WorldPlay AR-distilled Wan2.2-5B 上 21.42× 压缩接近 BF16 的 VBench 分数，紧预算下可达 30.09×。
- **[HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference](https://arxiv.org/abs/2612.15731)**（`2612.15731`）：长上下文 agent 负载里的稀疏 attention、RAG、recurrent 等子计算异构，适合在 GPU 与 FPGA 这类 SRAM 中心硬件间做比 prefill-decode 更细的分离部署，但此前依赖手写设备代码。HeteroLLM 提供 MPP 编程抽象（Python 侧开发、部署）、建模+profiling 引导的映射搜索与统一跨设备运行时；相比手工部署代码量少 3.5–63× 且性能不降，PCIe GPU-FPGA 上最高 1.66× 加速、能耗降 1.17–2.70×，以太网 AWS G6E+F2 上 2.5×，AWS Trainium 上 1.14×。
- **[SparseHBF: Efficient KV Management for Native Sparse Attention on High-Bandwidth Flash](https://arxiv.org/abs/2612.15728)**（`2612.15728`）：原生稀疏 attention 放到近 GPU 的 TB 级 HBF 上做 decode，会撞上写入阻塞并发读且无法被稀疏访问摊薄、细粒度 indexer key 页在 flash plane 间负载不均、动态稀疏选择造成读倾斜三个问题。SparseHBF 用 prefill 的选择统计只把高频 KV 写进 HBF，按请求给 indexer 分配专属 stripe 使其跨 plane 并行，并利用跨层、跨解码步的选择局部性在空闲读槽预取后续层可能选中的 KV；四个生产模型 trace 仿真上比 HBFlex 平均 2.06×（最高 25.2×），比 H3 / FlashAccel / SPLASH 高 2.36–7.13×。

## 二、推理框架

本期无新增 release：vLLM v0.35.0（12-08）、vLLM Ascend v0.30.0.post2（12-08）、SGLang v1.0.0（12-04）均已在往期收录。vLLM Blog 在 12-10 连发两篇有实质 kernel/调度内容的文章。

### vLLM Blog

- **[Optimizing Kimi K3.1 Pro on NVIDIA Vera Rubin: Up to 8× the Throughput of GB300](https://vllm.ai/blog/2026-12-10-kimi-k31-pro-vera-rubin)**：2.78T 参数、~105B 激活的 MoE（93 层里 KDA 线性 attention 与稀疏 attention 约 3:1）在 Vera Rubin NVL72 上按阶段换并行布局：prefill 低并发用 TP8+DCP8、高吞吐用 DEP+DWDP（dense 权重做分布式数据并行，省 58 GiB/GPU 给 KV），decode 低并发 TP16+DCP16、高并发 hybrid DP8×(TP4+DCP4)+宽 EP；DPLB 用 Dynamo 路由的上下文感知与 vLLM 调度器的每步时间预算压平 DEP 各 rank 的负载，DWDP 省下的 HBM 与 decode 余量合成跨 host DRAM 的 Mooncake 全局 KV pool（+2,752 GiB、+15%，最高吞吐下 prefix cache 命中率 95.5%）。kernel 侧为 Rubin 重建 batch-1 decode 路径（快 1.57×），Rubin 本地 MegaMoE 让高 batch MoE 层快 2.8×、持久化 KDA decode kernel 快 3.8×；最终同交互性下每 GPU 吞吐为 GB300 的 8.08×（103.5K tok/s/GPU @238 tok/s/user），峰值 175.8K tok/s/GPU。
- **[ZAYA1.5-8B-Diffusion on vLLM: Drafting and Verifying in One Forward Pass](https://vllm.ai/blog/2026-12-10-zaya1.5-8b-diffusion)**：8.8B 总参/1.3B 激活的 MoE 扩散模型，同一套权重既用 masked diffusion 起草 token 块、又自回归验证。vLLM 把它做成 single-forward 自投机解码：每个 decode step 带 8 条 causal verify 行与 16 条双向 mask canvas 行，一次 attention 同时验证当前 7-token draft 并起草下一块，无需独立 draft model 或额外前向；kernel 上一次 attention pass 同时读两类行的 KV cache，专家走 TensorRT-LLM 的 FP8 MoE kernel，top-1 router 融成单 kernel，draft head 与 Markov 采样跑 FP8，MI355X/MI350X 另有 HIP kernel。GB300 单卡上 1 请求吞吐 2.2×、128 请求 1.7×，GB200 为 2.1×/1.6×，MI355X 8 请求最高 1.8×，输出质量与自回归解码一致，开关是 `--speculative-config '{"method": "single_forward"}'`。

## 三、训练框架

本期无新增：Megatron-LM `core_v0.20.1` 已于 12-07 收录，此后无新 release。Tree-MSA（MiniMax 稀疏 attention 的 prefix 树训练系统）、CanonSparse（稀疏模式回放）、CoRoll（多版本 rollout 混合）等训练侧工作来自 arXiv，按来源归入算子内核。
