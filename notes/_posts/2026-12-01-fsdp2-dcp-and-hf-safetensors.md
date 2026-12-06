---
title: "FSDP2 为什么要用 DCP，它和 Hugging Face 的格式有何不同"
date: 2026-12-01 16:43:00 +0800
description: DCP 不是 FSDP2 私有格式，而是 PyTorch 的分布式检查点；它按 rank 分片落盘并能换拓扑加载。Hugging Face 默认的 safetensors 存的是完整逻辑权重，用途不同。
topics: [training-infra]
tags: [FSDP2, DCP, 检查点, Hugging Face]
---

## 问题

FSDP2 为什么还会提到一种 DCP 格式？它和普通的 `state_dict`、Hugging Face 的模型目录分别是什么关系。

## 要点

- DCP 不是 FSDP2 自己的格式，是 PyTorch 的 `torch.distributed.checkpoint`。FSDP2 的参数是 DTensor、按 rank 切开，官方推荐用 DCP 来存和恢复，所以看起来像「FSDP2 还有个 dcp 格式」。
- 它要解决的是分片权重怎么落盘、怎么再读回来：每个 rank 只写自己那份 shard，靠一份全局 metadata 记录切分；加载时可以换卡数、换并行布局，不必和保存时的 world size 完全一致。
- Hugging Face 常用的是 `save_pretrained` 那一套，权重现在默认是 safetensors。它存的是逻辑上完整的参数，给发布、Hub 和推理用，**不是按 rank 的训练切分**。
- 训练中途的可恢复检查点用 DCP；要发布或给 `from_pretrained` 用，再导出成 full state_dict / safetensors。

## 展开

和 `torch.save` 最大的差别有两点。每个检查点是一个目录，至少每个 rank 一个数据文件，常见名字是 `__{rank}_{n}.distcp`，另外有一份全局 `.metadata`；加载是原地写入，要先把目标布局的模型建好，DCP 往已有存储里填，而不是 `load` 出一个新对象。

换拓扑能加载，靠的是元数据，不是文件和 rank 一一对应。metadata 里按 canonical FQN 记录每个 tensor 的全局 shape、dtype，以及每一块 shard 的全局 offset、size，还有它落在哪个文件的哪段字节。加载时，每个 rank 拿自己现在持有的切分，和磁盘上各块求交集，该读哪段、写到本地 shard 的哪个位置都算得出来。所以 64 卡 FSDP 存的，可以在 32 卡、或者 FSDP+TP 的布局上读回来。保存时用了多少 rank，加载时并不需要知道。

和另两种常见方式比：

- **Full state_dict**（普通 `.pt` / safetensors）：先 all-gather 成完整权重再存。单文件好用，也方便给推理或别的框架，但大模型会把一台机器的内存打爆，保存也慢。
- **每个 rank 自己 `torch.save` 本地 shard**：能分片存，但没有统一的切分元数据，换并行度或换 FSDP1/FSDP2 基本读不回来。

所以 DCP 的位置是「分布式训练过程中的可恢复检查点」。推荐用法不再是自己拼 FSDP 的 state_dict 类型，而是用 `get_state_dict` / `set_state_dict`：

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

model_sd, optim_sd = get_state_dict(model, optimizer)
dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id="/ckpt/step_1")

model_sd, optim_sd = get_state_dict(model, optimizer)
dcp.load({"model": model_sd, "optim": optim_sd}, checkpoint_id="/ckpt/step_1")
set_state_dict(model, optimizer, model_sd, optim_sd)
```

这套 API 能处理 FSDP / `fully_shard`、DDP、TP 以及它们的组合，键名统一成未并行化模型的 FQN，optimizer 里的 parameter id 也会转成 FQN。`StateDictOptions(full_state_dict=True)` 可以改成 gather 出完整权重，那是另一条导出路径，不是 DCP 的默认形态。

实现上分三层：Planner 决定每个 rank 写/读哪些块，并做 reshard 规划；StorageWriter/Reader 负责实际 IO，默认是文件系统，也可以接别的存储；`save` / `load` 在 rank 之间协调。对象如果实现了 `state_dict` 和 `load_state_dict`（`Stateful`），`save` 会先调它的 `state_dict`。

还有一个常用但要小心的接口是 `dcp.async_save`。它先把 state_dict 暂存到 CPU（默认为此），再在另一线程里写盘，训练可以先继续。文档标明它仍是实验性的。代价是 CPU 内存会按每 rank 检查点大小上涨，一般建议同时只挂一个未完成的异步保存，用返回的 future 自己管生命周期。

几条实际限制也值得知道。官方明确不保证跨 PyTorch 版本的 state_dict 兼容。`use_collectives=False` 会改变落盘格式，同样标了实验性。HYBRID_SHARD 那类只该由一个 shard group 来存的场景，要传入对应的 process group。FSDP1 当年还有 `LOCAL_STATE_DICT` / `SHARDED_STATE_DICT` 那套扁平参数格式，和 DCP 不是一回事；FSDP2 不再用扁平参数，分片检查点这条路就收拢到 DTensor + DCP 上了。

Hugging Face 这边，一个典型模型目录大致是：`config.json`，`model.safetensors`（大模型则是 `model-00001-of-000N.safetensors` 加 `model.safetensors.index.json`），再加上 tokenizer、generation config。safetensors 的文件头是 JSON，标明每个 tensor 的名字、dtype、shape 和字节范围，后面是原始数值。不跑 pickle，所以比老的 `pytorch_model.bin`（本质是 `torch.save`）更安全，也能做内存映射、按需加载。分片 index 只是按文件大小把完整参数切成几份，方便下载和加载，不是按 rank 的训练切分。

和 DCP 的差别在于用途。HF 格式存的是逻辑上完整的参数，键名是模块 FQN，给发布、Hub、推理、别的框架用。DCP 存的是各 rank 的 shard 加切分元数据，给分布式训练恢复用，还能换拓扑加载；optimizer 状态一般也在 DCP 里，HF 权重文件通常没有。`transformers` / `accelerate` 保存 FSDP 模型时，常见做法也是先 gather 成完整权重，再写成 HF 这套文件，而不是直接把 `.distcp` 当 HF 格式。

## 还没确认的

- 上面的 API 和限制对过 PyTorch 当时的 main 文档，具体行为仍以所用版本的文档为准；跨版本加载官方本就不保证。
- `async_save` 标了实验性，不同版本的默认暂存位置、对训练步的阻塞范围，没有在这次对话里逐项跑实验。
- Hugging Face 生态里偶发的自定义保存路径（只存 shard、或直接对接分布式检查点）没有逐一核对，正文说的是 `save_pretrained` / `from_pretrained` 这条最常见的路。

## 参考

- [PyTorch Distributed Checkpoint 文档](https://docs.pytorch.org/docs/main/distributed/checkpoint.html)
- [异步保存 recipe](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
