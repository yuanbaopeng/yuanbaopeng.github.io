---
title: "MFU 怎么算，和 Tensor Core 利用率为什么常常不接近"
date: 2026-12-01 10:54:00 +0800
description: MFU 用的是模型理论算量除以峰值乘迭代时间，不是 profiler 量到的实际 FLOPs；它和 Tensor Core 利用率统计口径不同，数字往往差一截。
topics: [training-infra]
tags: [MFU, GPU, Tensor Core]
mathjax: true
---

## 问题

想弄清训练里常说的 MFU 到底怎么算才算准确，以及它和 GPU 上 Tensor Core 利用率是不是一回事。

## 要点

- MFU（Model FLOPs Utilization）是用一次迭代的**模型理论算量**，去除以**硬件峰值 × GPU 数 × 端到端迭代时间**。分子不是 profiler 量出来的实际 FLOPs。
- 和 HFU（Hardware FLOPs Utilization）的差别在分子：activation checkpointing / recompute 多算的那部分，MFU 不计，HFU 计。开了重算时，HFU 会明显高于 MFU，MFU 更能反映有效训练进度。
- Tensor Core 利用率通常明显高于 MFU，有时能差一截。它量的是流水线“有没有在动”的时间占比，窗口也常常只覆盖 kernel，而不是整步迭代。
- 判断训练效率仍以 MFU 为主；Tensor Core 利用率更适合查算子有没有打满、通信有没有把 GPU 晾着。

## 展开

标准写法是：

$$
\text{MFU} = \frac{F_{\text{model}}}{F_{\text{peak}} \times N_{\text{GPU}} \times t_{\text{iter}}}
$$

- $F_{\text{model}}$：一次迭代里前向加反向的理论 FLOPs，通常按 dense matmul 估算，训练约 $6ND$。$N$ 是非 embedding 参数量，$D$ 是这次迭代处理的 token 数（global batch $\times$ 序列长度）。attention 的 $O(S^2)$ 项一般另加，长序列时不能忽略。
- $F_{\text{peak}}$：单卡在当前精度下的峰值。例如 [A100 数据手册](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) 里 BF16 Tensor Core 是 312 TFLOPS；[H100 架构白皮书](https://dam-cdn.nvd.orangelogic.com/AssetLink/705n6ur546g0uk43w0117r17n8042d73.pdf) 里 SXM 的稠密 BF16 是 989.4 TFLOPS，带稀疏才是 1,978.9 TFLOPS。
- $t_{\text{iter}}$：端到端一步迭代时间，包含通信、optimizer、recompute，不只算 kernel 时间。测的时候要去掉首几步 warmup，在稳态下取平均。

精度上还要注意：峰值要和实际 dtype 对上，用了 FP8 就不要拿 BF16 峰值当除数；也别把稀疏峰值当真峰值，除非确实在用稀疏。$6ND$ 只是近似，MoE 要按激活参数和路由开销单独算；embedding、norm、softmax 通常占比很小。

工程上常见等价形式是用吞吐直接算，和按迭代算是同一回事：

$$
\text{MFU} = \frac{\text{tokens/s} \times 6N}{F_{\text{peak}} \times N_{\text{GPU}}}
$$

一般不要指望 Tensor Core 利用率和 MFU 接近，原因主要有三点。

第一，统计口径不同。Nsight / DCGM 里的 Tensor Active、Pipe Utilization，量的是 Tensor Core 流水线有没有在发指令的时间占比，不是算力达到峰值的比例。流水线一直在动，但因为 tile 形状、occupancy、尾波、等待结果等原因，实际吞吐可能只有峰值的一部分。所以利用率 70%，不等于拿到了 70% 峰值 FLOPs。

第二，时间窗口不同。MFU 的分母是整步迭代时间，包括 NCCL、optimizer、layout 变换、CPU launch 间隙。这些时间里 Tensor Core 是闲的。如果只看单个 GEMM kernel 的 Tensor Active，数字会好看很多；拉到端到端，就会往 MFU 靠，但通常仍更高。

第三，分子不同。MFU 只算模型理论算量。开了 activation checkpointing，重算的那些 matmul 会让 Tensor Core 很忙，但 MFU 分子不计入，HFU 才会计入。这时 Tensor Core 忙和 MFU 低可以同时成立。

softmax、norm、embedding、elementwise 走的是 CUDA Core / 普通 ALU，不算进 Tensor Core 利用率，但这部分通常不是两者拉开的主因。

更接近「芯片真正算到什么程度」的，是用 Nsight 或同一套计数器拿到的实际 Tensor Core FLOPs，去除以峰值，并且用整步时间做平均。这个更接近 HFU。再把它和 MFU 对比，差值大体就是 recompute、额外 kernel 和通信空闲。

## 还没确认的

- $6ND$ 是 dense Transformer 的常用近似，换到 MoE、混合注意力或带大规模查表记忆的模型时，分子要按实际前向/反向公式重算，不能直接套。
- 不同版本的 Nsight、DCGM 对 Tensor Active 的定义和采样窗口可能不完全一样，上面说的是常见用法，不是对某一个计数器配置的实测。

## 参考

- [NVIDIA A100 Tensor Core GPU 数据手册](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)（BF16 Tensor Core 312 TFLOPS）
- [NVIDIA H100 Tensor Core GPU Architecture](https://dam-cdn.nvd.orangelogic.com/AssetLink/705n6ur546g0uk43w0117r17n8042d73.pdf)（SXM 稠密 BF16 989.4 TFLOPS）
