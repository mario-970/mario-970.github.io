---
layout: post
title: "大模型技术日报 · 2026-12-05"
permalink: /operator-daily/2026-12-05/
date: 2026-12-05 23:59:00 +0800
tags: [大模型技术日报]
---

> 每日汇总：CUDA 开源仓 Release Notes（算子）、芯片动态、arXiv 算子内核论文。

## TL;DR

- **CCCL 把 CUB 的 block/warp 级集合原语接进 CuTe DSL**：`cuda.coop.cutlass` 0.1.0 允许 `@cute.kernel` / `@cute.jit` 直接调用 `reduce`、`inclusive_sum`、`radix_sort_pairs`、`topk_max_pairs`、`histogram` 等 CUB 实现，操作数可从 CuTe 寄存器张量、共享内存或 Blackwell TMEM 直接喂入，省掉手写 shuffle 与全局内存往返。
- **NVIDIA 提出 TFU（Tensor Flop Utilization）**：不依赖逐模型 FLOPs 公式，改用 DCGM 的 Tensor Core 占用率 × SM 频率 / 参考频率估算算力利用率；6,144 张 GB200 上 30 天验证与 MFU 平均差 1 个百分点，174 个任务相关系数 0.98，适合大规模集群持续采集。
- arXiv API 索引仍停在 12-03 批次，12-04、12-05 投稿尚未入库，本期无新增论文。

## 一、CUDA 开源仓 Release Notes（算子）

### CCCL

- **cuda.coop.cutlass 0.1.0** — [链接](https://github.com/NVIDIA/cccl/releases/tag/cuda-coop-cutlass-v0.1.0)：把 CUB 的 block 级与 warp 级集合算法带进 CuTe DSL 写的 Python GPU kernel。`@cute.kernel` / `@cute.jit` 可直接调用 `load`、`store`、`reduce`、`inclusive_sum`、`radix_sort_pairs`、`topk_max_pairs`、`histogram` 等 CUB 实现，block size、元素类型、item 数与共享内存 scratch 由接口自动推断，不必在 C++ 模板参数里重复声明。集合操作统一以 thread group（`this_block()` / `this_warp()` / sub-warp）为首参，同一套调用横跨 block、warp 与子 warp。数据可直接从 CuTe 寄存器张量、`SmemAllocator` 共享内存或 Blackwell `TmemAllocator` 张量内存进入 CUB，并在同一 kernel 内继续后续 Tensor Core / SIMT 计算，避免经全局内存中转。发布为纯 Python wheel，内置经过验证的 CCCL 头文件，链接时把用到的 CUB 调用编译为 LTO-IR 内联进 CuTe cubin；支持 Python 3.10–3.14、Linux x86_64/aarch64 与 Windows x64/Arm64，需 CUDA 13。

## 二、芯片动态

- **[Measure GPU Compute Efficiency at Scale with NVIDIA Tensor Flop Utilization](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)**（12-04）：MFU 依赖模型 FLOPs/token 与混合精度折算，跨集群易算错（608 个 H100 生产任务中 82 个 FLOPs 计算有误）；HFU 则要靠 Nsight 逐 kernel 计数，无法常态采集。TFU 改用 GPU 遥测：`TPA`（Tensor Core 流水线忙碌周期占比）× 当前 SM 频率 / 该卡发布峰值对应的参考频率，即可近似达到算力 / 峰值算力，且与精度无关（BF16、FP8、FP4 共用同一 Tensor 流水线）。落地只需 DCGM Exporter 每 ≤30 秒采集 `DCGM_FI_PROF_TENSOR_UTIL_RATIO`（旧版 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`）与 SM 时钟，并给 GPU 打上 job 标签。在 6,144 张 GB200 上对 MoE hybrid Mamba-Transformer 混合精度预训练跟踪约 30 天，TFU 与应用侧 MFU 平均差 1 个百分点以内、174 个任务相关系数 0.98；5,480 万 GPU 小时的集群统计中，通用 LLM 训练平均 TFU 17.2%，调优最好的任务达 30–40%。局限是只计 matmul、padding 与重算也会计入（矩阵乘测试中比 MFU 高 1–2 个点）。

## 三、arXiv 论文（算子内核）

> 本期增量窗口以 `fetch_state` 的 12-04 为基准，查询左界 12-02，返回 **149 条**（未顶到 `max_results=150`）：12-02 提交 **77 条**、12-03 提交 **72 条**，最新一条为 `2026-12-03T18:49Z`。12-03 的 72 条与上期快照数量一致，未出现追补新增；12-02 条目均已在往期覆盖。另用 `cat:cs.DC OR cat:cs.AR` 按提交时间倒序单独探测，最新仍为 12-03，确认 12-04、12-05 两批投稿尚未进入 arXiv 索引，留待下期补录；本期无新增论文。
