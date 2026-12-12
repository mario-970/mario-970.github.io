---
layout: post
title: "大模型技术日报 · 2026-12-12"
permalink: /operator-daily/2026-12-12/
date: 2026-12-12 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：算子内核、推理框架与训练框架的 Release Notes、社区动态与 arXiv 论文。

## TL;DR

- **算子内核**：cuDNN Frontend 1.35.1 修掉 grouped GEMM 与 BF16 权重梯度「输入信号由另一条流上的生产者提供」时的死锁，把 grouped GEMM 权重梯度的 PDL 支持扩到全部模式并支持调用方自带的 scheduler counter，grouped GEMM 新增 BF16 clamped SwiGLU / SiTU-GLU 融合，同时修正 SM100 SDPA 在 padded THD 布局下的错误前向结果。arXiv 侧 12-11、12-12 提交的论文仍未入库，本期抓到的 150 条与上期逐 id 完全一致。
- **推理框架**：vLLM / vLLM Ascend / SGLang 均无新 release，vLLM Blog 12-10 两篇之后无新文章。
- **训练框架**：Megatron-LM 无新 release。

## 一、算子内核

本期只有 cuDNN Frontend 一个正式 release；同一版本在 12-12 另有一个 `v1.35.1-rc.90204598` 候选构建（正文自述 wheel 版本即 1.35.1、会由 `promote_release.py` 提升到 PyPI），12-11 的 `v1.36.0.dev90062921` 仍是 nightly（*Not a supported release*），均不计条目。CUTLASS v4.9.0、cuda.coop.cutlass 0.1.0、TensorRT 11.5、NCCL v2.32.7-1 / nccl4py v0.7.0、cuda-python v13.5.1、MatX v1.2.0 已在往期收录。

### cuDNN Frontend

- **1.35.1** — [Release notes](https://github.com/NVIDIA/cudnn-frontend/releases/tag/1.35.1)：修复 grouped GEMM 与 BF16 权重梯度在「生产者位于另一条流、跨流提供输入信号」时的死锁——两个 kernel 现在都在最后一次 signal 等待后立即释放依赖工作；BF16 grouped GEMM 权重梯度支持全部 PDL 模式，并允许调用方传入 scheduler counter；grouped GEMM 新增 BF16 clamped SwiGLU 与 SiTU-GLU，`gate_then_up` 布局扩展到 SM100 / SM103 上更多前向与反向激活；修复 SM100 SDPA 对 padded THD 布局返回错误前向结果（剔除忽略所传序列偏移的 kernel）、FROST GEMM 与 attention 反向 kernel 的 PDL 同步，并让 `CUDNN_FRONTEND_DISABLE_PDL` 在 FROST 各 kernel 族一致生效；序列化时归一化 `GPUProfile.cudaDeviceId`，使该字段不随 GPU 枚举序变化。

### arXiv

本期无新增。增量窗口（`fetch_state` 基准 12-11，查询 submittedDate ≥ 12-09）返回的 150 条与上一期抓取逐 id 完全一致，提交日期只到 12-10 18:59Z，12-11、12-12 的批次尚未被 arXiv 索引；12-09 / 12-10 两批已在 12-11 那期逐 id 比对并收录，不再回捞。

## 二、推理框架

本期无新增：vLLM v0.35.0（12-08）、vLLM Ascend v0.30.0.post2（12-08）、SGLang v1.0.0（12-04）均已在往期收录；vLLM Blog 在 12-10 连发 Kimi K3.1 Pro 与 ZAYA1.5-8B-Diffusion 两篇后无新文章，12-09 的 NIM 部署介绍与 12-07 两篇亦已审阅（偏部署/产品视角，无 kernel 内容）。

## 三、训练框架

本期无新增：Megatron-LM `core_v0.20.1`（11-19）已在往期收录。NVIDIA Developer Blog 12-11 一篇零售导购助手的 Nemotron 应用文（*Serve More Shoppers at Once*）属纯应用场景，按收录规则不采。
