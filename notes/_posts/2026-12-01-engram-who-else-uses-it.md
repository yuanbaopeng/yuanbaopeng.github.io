---
title: "DeepSeek 的 Engram，还有哪些公司在用，196B 的表有多大"
date: 2026-12-01 18:43:00 +0800
description: Engram 是 n-gram 查表记忆，不是投机解码。公开用在生产模型里的，主要是 DeepSeek、阿里 Qwen 和腾讯混元；DeepSeek-V4.1-Flash 的 196B FP8 表大约 189 GiB。
topics: [training-infra, llm-agents]
tags: [Engram, DeepSeek, Qwen, 混元]
---

## 问题

DeepSeek 那套 n-gram 做法，有没有其他公司在用？如果 DeepSeek-V4.1-Flash 的 Engram 表是 196B 参数，落盘大概要占多少存储。

## 要点

- 这不是推理时的 n-gram 投机解码。Engram 来自 DeepSeek 的论文 [Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372)：把当前位置前几个 token 做哈希，去一张很大的静态表里取 embedding，再按当前 hidden state 门控后加进残差。表只查不参与计算，每 token 额外算力接近 $O(1)$。
- 现在公开在模型里用这套机制的，主要是阿里 Qwen 和腾讯混元。细节不完全照抄。Kimi、GLM、MiniMax 目前公开的主流模型里，没有看到采用。
- DeepSeek-V4.1-Flash 的技术报告写明：196B 的 Engram 参数，两张表都用 FP8，放在第 1 层和第 14 层（从 0 起算）。只按「196B × 1 字节」会少算 scale；按官方 FP8 检查点的表布局，两张表大约 189 GiB。
- 推理时地址由 token id 唯一确定，可以把表放到 host 内存再异步预取；技术报告同时写明，RL rollout 时这些表是常驻 GPU 的。

## 展开

DeepSeek 的设计是 2/3/4-gram、两处注入，并且还做 tokenizer 归一化压缩。V4.1-Flash 里，每个模块 8 个哈希头，每个 n-gram 阶的总 embedding 维是 2048，每张头大约 16M 行，表大小取互不相同的质数；表和 key/value 投影都是 FP8。

公开跟进的两家，名字不一定叫 Engram：

- [Qwen3.8-Flash-Next](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next/) 是开源的 Qwen4 架构预览。官方叫 N-gram Embedding，SGLang 配置里也叫 PLE。125B 主干之外另有 51B 的 N-gram Embedding，只在靠近网络前端的一层注入。闭源的 [Qwen4-Max](https://www.alibabacloud.com/blog/qwen4-max-explained-what-alibaba-clouds-new-flagship-model-can-do_603825) 也写了同样机制：N-gram Embedding 约 328B，挂在 2.4T 主干的第 2 层。
- [Hy4 flash](https://huggingface.co/tencent/Hy4-flash) 是腾讯混元的开源模型，模型卡直接写成 “N-gram embedding (Engram)”：2/3-gram，每阶 8 个哈希头，约 63.5B 参数，插在第 1、11、21、31 层（从 0 起算）。

所以「有没有其他公司在用」，指的是模型结构里有没有这张查表记忆，而不是推理引擎能不能加载。vLLM、SGLang 能跑这些已经带 Engram 的模型，本身不算这些引擎「在用」这套方法。

再说存储体积。技术报告写的是 196B 参数、两张表都用 FP8。按「196B × 1 字节」只有大约 183 GiB，还会少算每 32 个值一个 scale。按官方 FP8 检查点的表布局核对，每张表是大约 3.84 亿行、宽 256 的 FP8 E4M3，另加每 32 个值一个 UE8M0 的 scale；两张合计权重约 196.6B 个 FP8 值（约 182.8 GiB），scale 约 6.1 GiB，总共大约 **189 GiB**（约 203 GB，按二进制 GiB 计）。门控用的投影相比之下可以忽略。这两张表在官方 safetensors 里各占一个分片。

运行时体积还取决于怎么切、用什么精度，这一部分见下面「还没确认的」。

## 还没确认的

- 189 GiB 这个整数，来自对官方 FP8 检查点表头布局的核算（权重约 182.8 GiB，加上 scale 约 6.1 GiB）。这次整理没有重新打开官方仓里的分片逐字节复查，精确到个位的字节数仍以官方检查点为准。
- 对话里还提到：FP8 表按行切到 TP4 时，SGLang 实测整机 host 内存约 189 GiB；NVIDIA 的 NVFP4 检查点按 packed 存放时整机约 97 GiB，并称表上相对 L2 误差约 12%。这些运行时数字和量化误差，这次没有对照 SGLang 或 NVIDIA 的原始说明逐项复核。
- Qwen3.8-Flash-Next 的公开介绍只写了靠近网络前端的一层 N-gram Embedding，没有在这篇 LMSYS 文章里写成明确的层号。Qwen 是否沿用 DeepSeek 的 tokenizer 归一化，也没有在上述公开页里找到对应说明。
- 「Kimi、GLM、MiniMax 目前公开的主流模型里没看到」是对公开技术报告和模型卡的检索结论，不排除闭源或尚未公开的实现。

## 参考

- [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)
- [DeepSeek-V4.1-Flash 技术报告（arXiv）](https://arxiv.org/abs/2609.19969)（§2.4.2、§3.1.3 写明 196B、FP8、第 1/14 层，以及 RL rollout 时表常驻 GPU）
- [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [Qwen3.8-Flash-Next: Day-0 Support in SGLang](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next/)
- [Qwen4-Max Explained（转述官方规格：328B N-gram Embedding，挂在第 2 层）](https://www.alibabacloud.com/blog/qwen4-max-explained-what-alibaba-clouds-new-flagship-model-can-do_603825)
- [tencent/Hy4-flash 模型卡](https://huggingface.co/tencent/Hy4-flash)
