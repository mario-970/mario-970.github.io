---
layout: post
title: "大模型技术日报 · 2026-12-07"
permalink: /operator-daily/2026-12-07/
date: 2026-12-07 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **推理框架**：vLLM v0.34.0 把 KV cache 改为按 warmup 后实际空闲显存分配并默认开启，Model Runner V2 成为唯一 GPU runner，Blackwell 上最高 1.95× decode；vLLM Ascend v0.34.0rc1 的 MegaMoE 融合使 A3 W4A8 稳态 decode 吞吐最高 +13%；SGLang v1.0.0 拆分 FA3/FlashMLA kernel wheel，GB300 上 PD 吞吐最高 +59%。
- **训练框架**：Megatron-LM `core_v0.20.1` 新增 Mixture-of-Kittens MoE 后端，并把 fused MLA KV RoPE MXFP8 量化、THD attention graphs 等回移到 `core_r0.20.0` 分支。
- **算子内核**：CUDA 各仓本期无新增 release；arXiv 收录 DeltaFlow（GEMM 脉动阵列扩展到 Gated DeltaNet）与 GPU SQL 向量 join 算子。

## 一、算子内核

CUDA 各仓本期无新增 release；NVIDIA 博客本期无新的底层技术条目。

### arXiv

> 本期增量窗口返回 12-04 提交批次共 19 条（该批次此前未入库），逐条筛选后收录 2 条算子相关论文。

- **[DeltaFlow: Extending Systolic Arrays from GEMM to Gated DeltaNet Attention](https://arxiv.org/abs/2612.06791)**（`2612.06791`）：把 GEMM 脉动阵列扩展到 Gated DeltaNet，硬件支持依赖操作与 state/中间结果本地复用，并交错执行下一 chunk 的 state-independent 计算，减少重复访存与执行气泡。RTL 仿真下 GDN 端到端有效算力利用率 38.4%，分别为优化后 A100 与 TPU v6e 基线的 2.80× 和 10.38×；同一架构跑 GEMM 可达 89.0%。RTL、软件栈与综合流程已开源。
- **[Vector Joins in a GPU SQL Engine](https://arxiv.org/abs/2612.06699)**（`2612.06699`）：为 GPU 原生分析引擎 Sirius 实现向量 join 算子，基于 NVIDIA cuVS 暴力搜索，加入 fused per-row 阈值过滤与无损向量量化，join kernel 提速 7.2–9.7×。整条 exact join 比 Faiss 快 10–91×、比 CPU DuckDB 快 400–7,400×；分区近似 join 比 GPU IVF-SQ index join 快 3.0–18×。

## 二、推理框架

> 本期首次接入 vLLM / vLLM Ascend / SGLang，回补 30 天窗口内、往期未收录的 release。

### vLLM

- **v0.34.0** — [链接](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)：KV cache 改为按 CUDA graph capture 与 warmup 后实际空闲的显存分配，并默认开启（H200 上 MiniMax-M3 的 KV 容量从 433k 提升到 672k tokens），多数场景可移除 `gpu_memory_utilization`；Model Runner V1 删除，V2 成为唯一 GPU runner；默认 `--block-size` 从 16 改为 64（ROCm paged attention 仍为 16）。Blackwell 与 MI355X 上最高 1.95× decode（Step5 on GB200）、1.6× 吞吐（GLM-5.3-Flash）、长 prompt TTFT 快 1.24–1.40×。量化侧移除 Marlin W4A8 与 QuTLASS/`fp_quant`，W4A8 改用 `--quantization humming`。共 1,061 个提交。

### vLLM Ascend

- **v0.30.0.post1** — [链接](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post1)：修复 sliding-window 模型在 chunked prefill 下的 KV Pool 正确性（不再用历史 key 发布已释放的 sliding-window slot，bulk save 的源 block 保持到所有 worker 读完），并让 balance/dyntra 负载均衡调度器同步传播 `has_sync_kv_loads`，避免分层加载时外部 KV 同步读被推迟到 forward 之后。新增原生 packed MXFP4 权重支持（group size 32、无激活 recipe 的 weight-only 检查点走 W4A8 MXFP 后端 + 动态 MXFP8 激活），以及 A5 UBX/PCIe 镜像和分层 MC2 通信。
- **v0.34.0rc1** — [链接](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)：对齐上游 vLLM v0.34.0，重点优化 DeepSeek-V4.1-Flash 在 A2/A3/950DT 的 serving，并新增 Kimi-K3.1-Pro 支持（A3 走 W4A8，950DT 走 W4A8-MXFP）。shared host Engram 表在 4 节点 A3 3P1D 部署下最多降低约 75% 主机 Engram 内存；MegaMoE shared-expert 融合（`enable_fused_mc2=3`）配合 INT8 NZ 权重复用，使 A3 W4A8 稳态 decode 吞吐最高 +13%；另加 DSpark 自适应验证与 Prefill 分层 KV offload。
- **v0.32.0rc1** — [链接](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1)：新增 MiniMax-M3.1-Flash（A3/950DT，W8A8/MXFP8，A3 可选 FlashAttention-3）与 Qwen3.8-Flash-Next（A2/A3/950DT，W8A8、QSA/GDN attention、INT8 量化、PLE embedding 分片）。GLM-5.3-Flash 侧改进 PCP 与 `torch.compile` 兼容性、KDA RecoverSSM 状态更新，并新增 FP8 KeyPool Lightning Indexer cache。

### SGLang

- **v1.0.0** — [链接](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)：1.0 收紧启动参数校验，0.5 中仅告警的无效设置改为启动失败或 4xx。kernel 包明显瘦身：FA3 与 FlashMLA 拆为独立 wheel（`sgl-fa3`、`sgl-flash-mla`），`sglang-kernel` 不再捆绑 `triton_kernels`，`flash-attn-4` 默认不安装。sgl-router 0.1.0 取代 sgl-model-gateway，实验性 Rust 前端覆盖大部分 HTTP API；GB300 上 DeepSeek-V4.1-Flash PD 每 GPU 吞吐最高 +59%，长共享前缀首 token 快 49%。新增 12 个模型及 Cambricon MLU、T-Head SAIL PPU 支持，16GB 消费卡可通过 Paged Experts 跑 DeepSeek-V4-Flash（需 62GB 主机内存）。

### vLLM Blog

- **[Qwen4-35B-A3B on vLLM: Day-0 Support](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)**（12-04）：支持 hybrid Gated DeltaNet 与 Qwen Sparse Attention、NVFP4 KV cache、host 内存 N-gram embeddings 和 MTP，单张 B300 单请求 514 tokens/s。
- **[Day 0 support for Amazon Ergo on vLLM](https://vllm.ai/blog/2026-12-01-amazon-ergo)**（12-01）：1.1T MoE（55B active、1M context）在 GB300/GB200/B300/H200 上 Day-0 支持，使用 DeepGEMM MegaMoE、选择性 FP8 KV cache 与 DSpark 投机解码。
- **[Inferact and Red Hat AI bring speculative decoding to Kimi K3.1 Pro and Muse Spark Open](https://vllm.ai/blog/2026-12-01-inferact-redhat-speculative-decoding)**（12-01）：发布 DSpark 与 DFlash2 draft 模型，并配套改进 vLLM KV cache，使独立 draft attention 架构可用。

## 三、训练框架

> 本期首次接入 Megatron-LM，回补 30 天窗口内、往期未收录的 release。

### Megatron-LM

- **core_v0.20.1** — [链接](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.20.1)：新增 Mixture-of-Kittens MoE 后端，TransformerEngine 从 2.20 升级到 2.21。通过 backport 把 fused MLA KV RoPE MXFP8 量化、THD attention graphs、DSv4 FLOPs、MFSDP v2 EP checkpoint 支持、MLA query RoPE 连续加载和 embedding 梯度累加等改动合入 `core_r0.20.0` 分支。
