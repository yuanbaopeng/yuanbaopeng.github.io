---
title: "现在规划 2027，AI Infra 该盯哪些事"
date: 2026-12-02 14:08:00 +0800
description: 2027 的主线不是再写一套常规预训练框架，而是把换代硬件、新模型架构的训练栈，以及 agentic RL 做成能规模化运转的系统；推荐搜索也是系统化，而不是到了明年才开赛道。
topics: [training-infra, recsys-llm]
tags: [规划, Rubin, 生成式推荐, Semantic ID]
---

## 问题

在 2026 年底这个时间点规划下一年的工作，AI Infra 该盯哪些事？推荐和搜索场景是否另有一条主线；这些事是不是 2026 年行业还没做。

## 要点

- 主线不是再写一套常规预训练框架，而是把三件事同时做成能规模化运转的系统：换代硬件真正用起来，新模型架构（超稀疏 MoE、混合注意力、Engram 这类查表记忆）的训练栈，以及 agentic RL 成为一等公民的训推基础设施。预训练不会消失，但系统工作的增量会明显往后两项走。
- 推荐搜索和纯大模型不完全一样，负载一直是「超大稀疏 Embedding + 超长用户序列的稠密主干」。2027 更值得做的是用户级序列训练、稀疏与稠密的异构效率、Semantic ID 的生命周期，以及统一基座加生成式后训练。
- 这些方向 2026 年头部已经落地，不是到了 2027 才新开赛道。差别在于：2026 多是单点跑通和业务验证，2027 要把它们变成默认的基础设施，并补上还没系统化的部分。

## 展开

### 大模型 Infra

**硬件与集群形态。** Rubin 已经开始落地：AWS 在 2026 年 12 月 1 日宣布 [P7-VeraRubin / P7-Rubin](https://aws.amazon.com/about-aws/whats-new/2026/12/amazon-ec2-p7-verarubin-rubin-available/) 正式可用，面向万亿级 MoE、长上下文和 RL 后训练。2027 年的工作是把这一代用到规模，并准备下一代，而不是等芯片发布才动手。官方路线上，Rubin Ultra 瞄准 2027 下半年；[Trainium4](https://aws.amazon.com/ai/machine-learning/trainium/) 也是下半年，相对 Trainium3 宣称 MXFP4 算力 10 倍、MXFP8 5 倍、BF16 9 倍，带宽 5 倍、容量 2 倍。国内则是昇腾 960：按华为全联接大会上的口径，[960DT 计划 2027 年一季度就绪，960PR 三季度](https://www.tomshardware.com/tech-industry/artificial-intelligence/huawei-details-ai-accelerator-roadmap-pulls-in-next-generation-ascend-npus-by-quarters-fp4-performance-of-the-ascend-960pr-doubles-expectations)，[超节点可扩展到 4096 卡](https://www.huawei.com/cn/news/2026/9/hc-ascend960-supernode)。Kyber 机柜是否会滑到 2028 仍是供应链传闻，不宜把下一代的准时放量当成前提。

**训练框架要同时吃三种负载。** 超稀疏 MoE 和更大的专家并行会继续主导通信与显存切分；混合注意力会改 kernel、重计算和上下文并行；Engram / N-gram 查表记忆已经进了 DeepSeek、Qwen、混元的生产模型，训练侧要处理超大表的切分、all-to-all 和 host 卸载，见[同一周的 Engram 札记](/notes/2026/12/engram-who-else-uses-it/)。精度上，FP8 训练已经是现实能力，FP4 会先在推理和定制芯片上铺开，训练稳定性、缩放和通信量化值得单独立项。训练侧的 KV cache，会在长序列分块和 RL 前缀复用里变成常规能力，而不只是推理优化，见[训练里也会用 KV cache 吗](/notes/2026/12/kv-cache-in-training/)。

**Agentic RL 是 2027 很值得押的系统题目。** 负载会拆成计算密集的 prefill、带宽密集的 decode、CPU 重的环境和突发的 reward，再叠加长尾轨迹。业界已经在往轨迹级异步、训推分离、有界 stale 的权重同步，以及跨实例迁移 KV、少做 re-prefill 走。阿里 [RollArt](https://www.usenix.org/conference/osdi26/presentation/gao) 在 3000 卡以上的生产集群上，训过千亿级 MoE；美团 [DORA](https://arxiv.org/abs/2604.26256) 则在多版本策略共存时做资源重切分和 KV 迁移。沙箱密度、中断恢复、rollout 与 trainer 的吞吐匹配，会直接决定有效算力，不只是算法选择。

**长上下文会把存储和互联拉进训练系统。** Agent 把上下文和交互频率同时拉高后，KV 会从卡内 HBM 走到 DRAM、本地 SSD，再到集群共享的大容量缓存。华为已经把 [PB 级 KV 和统一总线](https://www.huawei.com/cn/news/2026/9/hc-ascend960-supernode) 当成 2027 超节点的一部分；即便不买这套硬件，多层 KV、前缀缓存、命中率与一致性，也会变成训练和推理共用的基础设施问题。

**有效算力、容错和国产双栈。** 对做系统的人来说，2027 的硬功夫是故障恢复、弹性扩缩、检查点（包括 [DCP 这类按拓扑恢复](/notes/2026/12/fsdp2-dcp-and-hf-safetensors/)），以及通信占主导时还能把 [MFU](/notes/2026/12/mfu-and-tensor-core-utilization/) 做上去。国内还要并行维护英伟达和昇腾两套栈：能跑起来之后，原生训练和编译栈会更关键。

### 推荐搜索 Infra

和纯大模型训练最大的差别，在于负载一直是「超大稀疏 Embedding + 超长用户序列的稠密主干」。快手 [OneRec](https://arxiv.org/abs/2506.13695) 把训练 MFU 做到 23.7%，已经算明显接近 LLM，但也说明这里还有很大的系统空间。GPU 参数服务器、跨卡统一 Embedding 表、缓存和预取，会继续是训练栈的核心，不是附属组件。

第二件是按用户组织样本，而不是按曝光复制序列。美团 [MTGR](https://tech.meituan.com/2025/05/19/Meituan-Generative-Recommendation.html) 和后来的统一基座 [MTFM](https://tech.meituan.com/2026/09/22/Meituan-Foundation-Model-for-Recommendation.html)，以及 [OneTrans-V2](https://arxiv.org/abs/2609.28589) 的 Sequence-Native Training，都是把同一用户的多次曝光、甚至检索/粗排/精排，摊在一次序列编码上。行为序列是追加的、用因果注意力，前缀算一次就能被后面的曝光复用。配套的是 jagged/变长算子、按时间戳做掩码防穿越，而不是靠 padding。MTFM 已经把多业务统一精排做成「一图训练、分业务部署」，单样本算到 192 GFLOPs，在线推理成本反而下降 24%。

第三件是把 Semantic ID 当成独立基础设施。生成式检索和推荐都在把商品编成短码再让模型生成，快手电商 [OneMall](https://arxiv.org/abs/2601.21770)、[Shopify 的 SID-LLM](https://arxiv.org/abs/2611.08804) 都是这条路。Infra 要管的是码本生命周期、商品上下架和同款归并、直播这类会变的 ID，以及中间层码本过热形成的「沙漏」。这件事为什么不能只交给算法、也不能只当普通特征存，见[同一天的续篇](/notes/2026/12/semantic-id-as-infra/)。

第四件是搜索不要只押端到端生成。美团 [搜索 3.0](https://tech.meituan.com/2026/08/20/01-meituan-Query-3.0.html) 是用 LLM 给 Query、商家、商品出语义向量，再注入传统精排，覆盖率和难负样本比模型本身更常成为瓶颈。2027 更可能是双轨：检索侧 Semantic ID 生成，排序侧长序列生成式精排，中间再用表征把语义信号灌进仍在服役的级联模型。美团也验证过，生成式精排如果丢掉交叉特征，效果会掉得很厉害。

第五件是推荐和搜索自己的后训练。OneMall 已经用在线排序模型当 reward，做 DPO/GRPO；Shopify 也用强化学习提高搜索相关性。这里的 rollout 不是写代码，而是曝光、点击、转化和延迟约束下的生成，但系统结构跟 agentic RL 很像：奖励来自在线模型、要处理策略滞后，生成 SID 还可以配多 token 预测来降延迟。

在线侧要同时做两件事：用户历史的 KV cache，以及 Embedding 热缓存（热行在 GPU，整表在 CPU）。NVIDIA 给 [HSTU](https://developer.nvidia.com/blog/deploying-an-hstu-generative-recommender-with-nvidia-dynamo-triton/) 的部署路径就是这个组合。用户反复进场、历史大部分不变、只多几个新行为和一批候选，不缓存的话训练和推理都会在重复算同一段序列。

### 和 2026 年的差别

2026 已经做成的，正好就是前面那些方向。生成式推荐和检索已经进生产：快手 OneRec、电商侧 OneMall，美团 MTGR 更早全量，2026 年又做成跨业务的 MTFM。用户级样本、Semantic ID、搜索里用 LLM 表征灌进传统精排、用在线排序模型做 DPO/GRPO，以及用户历史 KV cache 加 Embedding 热缓存，这些在 2026 都有公开的落地或部署路径。大模型 Infra 也一样：Engram 已经进生产模型，异步 RL、训推分离也有大规模实践，Rubin 在 2026 年底已经开始提供。

2026 还没做成、更值得写进 2027 规划的，是系统化而不是换题目。生成式训练效率仍明显落后 LLM，OneRec 把 MFU 做到 23.7% 已经算往前赶了一大步。级联统一、多场景基座还只在少数团队跑通，大多数链路仍是检索、粗排、精排各训各的。Semantic ID 的码本更新、商品变更和「沙漏」还没有稳定的生命周期管理。搜索也还没有被端到端生成替换，生成式精排一旦丢掉交叉特征，效果仍会掉。推荐和搜索的强化学习有了，但还远不如大模型后训练栈完整。

所以规划 2027，不宜写成「开始做生成式推荐」，更准确的是：把 2026 已经验证过的能力，做成可复用的训练框架、编码体系和在线服务，并专攻效率、统一和生命周期这些还没闭环的部分。

## 还没确认的

- 这是按 2026 年 12 月初的公开进展做的规划判断，不是某一家内部路线图，也不是对 2027 年一定发生什么的预测。
- Rubin Ultra 的 2027 下半年节奏、Kyber 是否推迟，都属于官方路线或供应链传闻，不能当成已经锁定的供货计划。
- 昇腾 960DT / 960PR 的季度节点，来自华为全联接大会后的公开报道，华为那篇超节点新闻稿本身没有写这两款芯片的就绪时间。
- 对话里还提到国内昇腾推理「大约是竞品的 30%–40%、三卡打一卡」的公开口径，这次没有找到可直接引用的官方技术报告，没有写进正文。
- 「大多数链路仍是检索、粗排、精排各训各的」「推荐搜索的 RL 还远不如大模型后训练栈完整」，是对公开文献覆盖面的归纳，不是行业普查。

## 参考

- [Amazon EC2 P7-VeraRubin / P7-Rubin 正式可用（2026-12-01）](https://aws.amazon.com/about-aws/whats-new/2026/12/amazon-ec2-p7-verarubin-rubin-available/)
- [AWS Trainium（含 Trainium4 相对 Trainium3 的公开倍数）](https://aws.amazon.com/ai/machine-learning/trainium/)
- [华为发布昇腾 960 超节点](https://www.huawei.com/cn/news/2026/9/hc-ascend960-supernode)
- [Tom's Hardware 对昇腾 960DT / 960PR 节奏的报道](https://www.tomshardware.com/tech-industry/artificial-intelligence/huawei-details-ai-accelerator-roadmap-pulls-in-next-generation-ascend-npus-by-quarters-fp4-performance-of-the-ascend-960pr-doubles-expectations)
- [RollArt: Disaggregated Multi-Task Agentic RL Training at Scale（OSDI 2026）](https://www.usenix.org/conference/osdi26/presentation/gao)
- [DORA: A Scalable Asynchronous Reinforcement Learning System for Language Model Training](https://arxiv.org/abs/2604.26256)
- [OneRec Technical Report](https://arxiv.org/abs/2506.13695)
- [MTGR](https://tech.meituan.com/2025/05/19/Meituan-Generative-Recommendation.html)、[MTFM](https://tech.meituan.com/2026/09/22/Meituan-Foundation-Model-for-Recommendation.html)
- [OneTrans-V2](https://arxiv.org/abs/2609.28589)
- [OneMall](https://arxiv.org/abs/2601.21770)
- [SID-LLM（Shopify）](https://arxiv.org/abs/2611.08804)
- [美团搜索 3.0](https://tech.meituan.com/2026/08/20/01-meituan-Query-3.0.html)
- [Deploying an HSTU Generative Recommender with NVIDIA Dynamo and Triton](https://developer.nvidia.com/blog/deploying-an-hstu-generative-recommender-with-nvidia-dynamo-triton/)
