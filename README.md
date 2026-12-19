# SAG-Mem 复现与长程噪声压力测试（LoCoMo：temporal + multi-hop）

本仓库对 **SAG-Mem**（arXiv [2611.33124](https://arxiv.org/abs/2611.33124)，Zleap AI）做了独立复现，并在此基础上做了两组压力测试：

1. **长程对话噪声**：把 LoCoMo 的语料放大到 10 倍；
2. **人工植入的链式多跳题**。

所有实验记录都在仓库里，包括每题的检索证据、回答、判分、API 用量和日志。

> **最新进展（2026-12-19）**：结论是要训练一个小模型替代 JEV 做证据挑选，交接文档见 [docs/SELECTOR_HANDOFF.md](docs/SELECTOR_HANDOFF.md)，下文第 3.7 节是摘要。
>
> 时间：2026-12-14 至 2026-12-19。
> 模型：Reader 和 Judge 都用 gpt-4o-mini，JEV 用 `jev-1.14.0`（经 relayrouter）。
> 总花费：约 \$4.66（按列表价折算）。

---

## 0. 一句话结论

- **干净的 LoCoMo 上，SAG-Mem 的指标确实亮眼。**
  - 同一个回答模型、同一个 judge 下，multi-hop 和 temporal 都比 E2-Mem、Mem0 和 Mem0g（图版本）高 7–32 分。
  - multi-hop 复现出了论文的数字。
- **长程噪声下，SAG 会明显退化。** 语料放大到 10 倍时：
  - multi-hop J 从 77.0 降到 60.6，有据 J（判对且检索到了金标准证据）从 75.2 降到 54.6；
  - 证据召回从 83.5% 降到 55.1%。
  - 瓶颈在 BM25 第一轮候选池：JEV 只能在候选池里挑，挑不到池外的证据。
- **桥接名字全局唯一时，链式题扛得住噪声。** 植入的链式题（靠一个唯一的名字串起两跳）在 10 倍噪声下没有退化：第 2 跳靠扩展轮里的桥接名字召回，两跳证据 100% 送到了 reader。但这是对 SAG 最有利的设定。
- **桥接实体一旦关联大量无关事实（高扇出），SAG 的扩展检索就会失效。** 名字保持唯一，第 1 跳保持容易召回，零成本检索实验的结果是：
  - 在约 2,000 块的语料里，桥接实体多出现在 20 个块中，必须靠扩展才能找到的第 2 跳，召回就从 100% 降到 38.5%；多出现 100 次时降到 15.4%。
  - 这还是理想 JEV 种子下的上限。
  - 原因是 20 个扩展词轮流分 50 个候选名额，第 2 跳被同名的无关块挤掉。
- **"SAG 能不能替代图"目前还没有答案。** 图基线没有在同样的噪声数据上跑过。

---

## 1. 出发点

SAG-Mem 的思路是不建图：
- 存储时只把原始对话切块，建 BM25 索引，不调用任何 LLM；
- 检索时由一个判别模型 **JEV** 多轮挑选候选块，并用选中块里的词做扩展检索。

论文报告它在 LoCoMo 的 temporal 和 multi-hop 上超过 Mem0、Zep 等基于抽取或图的记忆系统，而构建成本为 0。

我们想回答两个问题：

1. **指标是否真的亮眼？** 统一回答模型和 judge 之后，它是否仍然领先？
2. **这种"替代图"的方案在长程对话里是否可行？**
   - 我们的假设：在大规模长程对话里，用来连接 query 和真正证据的"初级证据"可能因为和 query 相似度低，被大量噪声淹没。
   - 图结构靠实体链接跳转，SAG 靠 BM25 候选池加扩展词。在噪声下，SAG 可能退化得更严重。
   - LoCoMo 每段对话只有约 200 个块，BM25 取 50 个候选就覆盖了 20–38% 的语料。所以在 LoCoMo 上，这个问题被掩盖了。

---

## 2. 复现对象与我们的配置

| | 论文 | 本次 |
|---|---|---|
| 代码 | [Zleap-AI/SAG-Mem-Benchmark](https://github.com/Zleap-AI/SAG-Mem-Benchmark) | 同一份代码，**未修改**（commit `d72551e`），引擎 `zleap-sag2==0.4.0` |
| 检索参数 | BM25 取 50 个候选 → JEV 打分 → 前 10 个作种子做词项扩展 → JEV 重新打分 → top-20 | 相同（`candidate_k=50, max_hops=1, messages_per_chunk=3, top_k=20`） |
| JEV | `typesafe/jev-1.14`（闭源托管模型） | relayrouter 上的 `jev-1.14.0`，接口 `/v1/systemone` |
| Reader / Judge | Qwen3.6-35B-A3B 或 DeepSeek-V4.1-Flash，模型自己给自己判分 | **gpt-4o-mini**，同样自己给自己判分 |
| 指标 | LLM 判分的二值准确率 J（Mem0 的 ACCURACY_PROMPT），不是 F1 | 相同；另外报告证据召回和"有据 J" |
| 题目 | LoCoMo 全部 1,986 题 | 只跑类别 1（multi-hop，282 题）和类别 2（temporal，321 题），共 603 题。索引覆盖全部 10 段对话：5,882 条消息，2,058 个块 |

读论文时注意到的问题，以及基线是否对齐，见 [docs/BASELINE_ALIGNMENT.md](docs/BASELINE_ALIGNMENT.md)。

---

## 3. 实验与结果

### 3.1 主复现（603 题，\$0.95）→ [docs/RESULTS_2026-12-14.md](docs/RESULTS_2026-12-14.md)

| | 本次（gpt-4o-mini） | 论文 Qwen 配置 | 论文 DeepSeek 配置 |
|---|---:|---:|---:|
| Multi-hop（282 题） | **76.95** ±4.9 | 75.89 | 79.79 |
| Temporal（321 题） | **72.90** ±4.9 | 79.44 | 82.24 |

- **Multi-hop 复现成功。**
- **Temporal 偏低，但原因不在检索。** temporal 的证据召回@20 有 95.4%；答错的 87 题里有 64 题是 reader 回答"No information available"，也就是拒答。拒答指令来自 SAG 自带的回答 prompt。

### 3.2 实验 B：换成 Mem0 公开的回答 prompt，并和基线对比（\$0.36）→ [docs/BASELINE_ALIGNMENT.md](docs/BASELINE_ALIGNMENT.md) 第 6 节

检索结果直接复用（逐题核对哈希后回放），只换回答 prompt，用 Mem0 评测代码里的 `ANSWER_PROMPT_ZEP`。

| 系统 | 回答 prompt | Multi-hop | Temporal | 来源 |
|---|---|---:|---:|---|
| **SAG-Mem** | Mem0 公开 prompt | **73.05** | **83.80** | 本次 |
| SAG-Mem | SAG 自带 prompt | 76.95 | 72.90 | 本次 |
| E2-Mem | 按 LoCoMo 调过的 prompt | 64.89 | 76.01 | E2-Mem 论文 |
| Mem0 | — | 53.19 | 52.02 | E2-Mem 论文的重跑 |
| Mem0g（图） | Mem0 公开 prompt | 65.71 | 58.13 | Mem0 论文（已按类别纠正） |

所有行的回答模型都是 gpt-4o-mini，judge 都是 Mem0 的 ACCURACY_PROMPT。

- 换 prompt 后，temporal 提高 10.9 分（p<0.0001）：拒答从 65 题降到 1 题。
- multi-hop 下降 3.9 分，不显著（p=0.23）。原因是回答被限制在 5–6 个词，列举型答案会被截断。
- 对外比较固定用 Mem0 prompt 这一行，不在两种 prompt 里挑分高的。

### 3.3 加噪实验 · 阶段 0：零成本的候选池上限分析（\$0.023）→ [docs/NOISE_STAGE0.md](docs/NOISE_STAGE0.md)

**怎么加噪：**
- 每段 LoCoMo 对话后面接上另外 N 段对话的全部会话，N 取 0、1、3、5、9。
- 干扰对话的说话人改名成目标对话的两个人，所以干扰内容看起来像"同两个人更长的聊天记录"。

**怎么测：**
- 不调用 JEV，只用 SAG 原有的检索代码，假设 JEV 判分完全正确。
- 统计金标准块进入候选池的比例：第一轮 BM25 的 top-50，加上扩展轮。
- 校验：N=0 时，601/601 题的候选列表和正式运行的记录逐项一致。

| 干扰对话数 | 块/段 | MH 候选池召回 | MH 证据全中 | 金标准中位排名 | Temporal 候选池召回 |
|---:|---:|---:|---:|---:|---:|
| 0 | 208 | 82.2 | 63.7 | 25 | 97.0 |
| 3 | 823 | 62.4 | 40.2 | 51 | 88.2 |
| 9 | 2,058 | **53.7** | **30.2** | 104 | 83.0 |

另外，用 gpt-4o-mini 给 282 道 multi-hop 题按推理结构分类：
- **聚合式 258 道**（围绕同一个人收集、计数或列举）；
- 对比式 21 道；
- **链式只有 3 道**。

所以 LoCoMo 本身测不出链式推理，见 3.5。

### 3.4 加噪实验 · 阶段 1：用真实 JEV 跑完整流程（\$2.05）→ [docs/NOISE_STAGE1.md](docs/NOISE_STAGE1.md)

**有据 J** = 判为正确，并且给 reader 的 20 个块里至少有一条金标准证据。

单独统计这个指标的原因：改名后，干扰对话里别人的经历也成了目标人物的"事实"，而 Mem0 的 judge 比较宽松。不统计的话，靠干扰内容"蒙对"的题也会算进准确率。

**Multi-hop（282 题）**

| 干扰对话数 | J | 有据 J | 证据召回@20 | 证据全中 | 对→错 / 错→对 | McNemar p |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | **77.0** | **75.2** | 83.5 | 62.9 | — | — |
| 3 | 66.3 | 63.1 | 64.5 | 42.1 | 38 / 8 | <0.0001 |
| 5 | 64.9 | 61.3 | 60.9 | 36.0 | 42 / 8 | <0.0001 |
| 9 | **60.6** | **54.6** | 55.1 | 30.6 | 55 / 9 | <0.0001 |

**Temporal（+9）：** J 从 72.9 降到 65.1，证据召回从 95.4 降到 88.5。

- 真实的证据召回和阶段 0 的预测（62.4 / 58.2 / 53.7）几乎重合，说明瓶颈在 BM25 第一轮候选池，不在 JEV。
- 每题的 JEV token 恒定在约 2.8 万。成本不随语料变大而增加，但召回会下降。

### 3.5 链式多跳题：植入桥接事实（\$1.11）→ [docs/CHAIN_QUESTIONS.md](docs/CHAIN_QUESTIONS.md)

**先试了从 LoCoMo 原文挖链式题。** 试点 2 段对话只得到 4 道，质量也差，因为 LoCoMo 里反复出现的实体太少。于是改为人工植入。

**植入方法：**
- 每段对话规划 15 个虚构实体，比如治疗师、教练、宠物。名字取自一个与语料无重名的名字池。
- 每个实体写两条消息插入对话：
  - **第 1 跳**：用名字加描述介绍它，例如"我开始看一位叫 Ravina 的新治疗师"。
  - **第 2 跳**：隔至少 3 次会话之后，只用名字说一条新事实。
- 每个实体出两道题：
  - **链式题**：只用描述指代，例如"Melanie 新看的治疗师怎么了？"
  - **直接题**（对照组）：直接用名字问。
- 自动校验 8 项（第 2 跳单独答不了、第 1 跳单独答不了、全上下文能答对、质量审查等）。150 个计划实体里保留了 46 个，即 46 道链式题 + 46 道直接题。

| 干扰对话数 | 第 2 跳靠扩展轮召回 | 两跳都给到 reader | 链式 J（SAG prompt） | 链式 J（Mem0 prompt） | 直接题 J |
|---:|---:|---:|---:|---:|---:|
| 0 | 39% | 100% | 78.3 | 89.1 | 93.5–100 |
| 3 | 52% | 100% | 76.1 | 93.5 | 93.5–100 |
| 9 | 57% | 100% | 69.6 | **89.1** | 95.7–97.8 |

- **检索没有被噪声击穿。** 噪声越大，第一轮漏掉的第 2 跳越多，但每次都由扩展轮补回。桥接名字 100% 出现在扩展词里。
- **SAG prompt 下的下降全部来自拒答。** +9 时错的 14 题都是拒答，而两跳证据都在上下文里。换成 Mem0 prompt 后，从干净到 +9 没有一道题由对变错。
- **剩余错误主要是构造瑕疵**：同一段对话里植入了同类实体，例如两位治疗师，导致问题有歧义。

### 3.6 桥接实体高扇出：免费阶段（\$0）→ [docs/FANOUT_STAGE0.md](docs/FANOUT_STAGE0.md)，设计见 [docs/BRIDGE_STRESS_DESIGN.md](docs/BRIDGE_STRESS_DESIGN.md)

3.5 的植入名字全局唯一，只出现在两跳那两条消息里。这一组只改变一个变量：让桥接实体关联越来越多的无关事实，其余保持不变（名字唯一，第 1 跳容易召回）。

**构造：**
- 对 46 个植入实体，每个实体单独一份语料，插入 k 条含它名字的无关消息，k = 0、5、20、50、100。
- 这些消息和问题、答案没有共享实词，每条单独落在一个块里。
- **对照组：** 同样的消息，但名字换成 k 个互不相同的假名。语料大小相同，桥接名字仍然唯一。

**检索：** 用 SAG 自己的代码，种子用理想 JEV（乐观上限），不调用任何 API。校验：k=0 时，用真实 JEV 种子重放，与链式题真实运行的检索轨迹 92/92 一致。

**必须靠扩展才能召回的第 2 跳，最终进入候选池的比例：**

| 基础语料 | k=0 | k=5 | k=20 | k=50 | k=100 | 对照组（任意 k） |
|---|---:|---:|---:|---:|---:|---:|
| 干净植入语料（约 200 块/段，18 题） | 100% | 100% | 72.2% | 38.9% | 38.9% | 100% |
| +9 干扰对话（约 2,000 块/段，26 题） | 100% | — | **38.5%** | — | **15.4%** | 100% |

- **退化完全来自扇出本身。** 对照组语料一样大，但在所有档位都是 100%。
- **大语料里的失败方式几乎都是名额挤占：** 名字仍在扩展词里，但 20 个扩展词轮流分 50 个候选名额，第 2 跳在同名块中的名次中位数，k=20 时是 11，k=100 时是 51，排不进去。小语料里，名字被挤出扩展词（df/N 大导致 idf 低）和名额挤占各占一半。
- **单跳题也受影响：** 在 +9 语料、k=100 时，问题里直接写出名字的直接题，候选池召回降到 58.7%。
- **下一步：** 付费阶段用同类型的干扰事实，跑真实 JEV、SAG + dense 混合召回、图基线和 Full Context。要回答的问题是：图能否靠关系感知的选边，在高扇出节点上选中正确的边。

### 3.7 后续（2026-12-17 至 12-19）：规模、维基多跳、和融合检索对比、换掉 JEV → [docs/SELECTOR_HANDOFF.md](docs/SELECTOR_HANDOFF.md)

方向调整为：我们自己的记忆系统已经是 BM25 + 向量融合检索，只有先找到融合检索明显吃亏的题型，才值得引入 SAG 式模块。

- **LongMemEval M（约 3,260 块 / 题）**：交 20 条时，纯向量检索 83.4，不低于原版 SAG 的理想上限 82.2。这类题不需要图（[docs/SCALE_VARIANTS.md](docs/SCALE_VARIANTS.md)）。
- **维基多跳（2Wiki、MuSiQue）**：2Wiki 上融合检索明显不如 SAG2；在融合检索后加 SAG 实体扩展（不用模型挑种子），候选覆盖从 71.1 / 78.6 升到 93.0 / 85.1（[docs/MH_GATE.md](docs/MH_GATE.md)）。
- **LoCoMo 对齐对比**：交 20 条、token 对齐时，真实 SAG-Mem 79.2，显著高于融合 65.7 和纯向量 70.0。但优势来自 JEV 挑选：同样约 97 条候选，SAG 池覆盖 83.5，融合池 92.3（[docs/LOCOMO_FUSION.md](docs/LOCOMO_FUSION.md)）。
- **换掉 JEV**：gpt-4o-mini 在同一个候选池上比 JEV 低约 9 个百分点；现成重排器在多跳题上低 20 多个百分点。
- **下一步**：训练一个小模型替代 JEV 做证据挑选。任务定义、可直接使用的数据（`results/selector_data/`）、评测脚本（`scripts/eval_selector.py`）和 SFT / RL 建议见 [docs/SELECTOR_HANDOFF.md](docs/SELECTOR_HANDOFF.md)。

---

## 4. 结论

1. **在 LoCoMo 原始规模下，SAG-Mem 的指标是真实的，且领先。** 构建成本为 0，同等条件下 multi-hop 和 temporal 都高于 E2-Mem、Mem0、Mem0g。temporal 对回答 prompt 很敏感，主要体现在拒答上。
2. **LoCoMo 的规模掩盖了 SAG 的结构性弱点。** SAG 的召回上限由 BM25 第一轮候选池（固定 50 个）决定。语料放大 10 倍后：
   - multi-hop 有一半的金标准块落在候选池外；
   - 有据 J 下降 20.6 分。
   - 加大 JEV 的算力救不回来，因为 JEV 只能在池内挑。
3. **扩展轮能救"有唯一锚点"的链式题，救不了分散的聚合式题。**
   - 链式题：只要第 1 跳被选中，它里面的稀有名字就会成为扩展词，把第 2 跳拉回来。
   - 聚合式题：证据分散在多次会话里，彼此没有共享的稀有词，扩展词在噪声里越来越多地拉回干扰块。
4. **桥接词的区分度是 SAG 动态扩展检索的硬瓶颈。** 名字唯一、第 1 跳也找到了，只要桥接实体关联的无关块变多，第 2 跳就会在扩展候选的名额分配中被挤掉。长期对话里被反复提到的人或物，正是这种情况。
5. **对"SAG 能否替代图"的判断：**
   - 短对话或中等规模下可以替代，而且更便宜。
   - 长程大规模对话下，聚合类问题和高扇出桥接的链式问题都会明显退化；唯一稀有桥接的链式问题不退化。
   - 图方法在同样条件下表现如何没有测，所以还不能下"图更好"的结论。高扇出场景是最适合拿来对照的。

## 5. 局限与未做的实验

- **图基线没有在加噪数据或植入数据上跑过。** Mem0g、Zep 等的数字都来自干净的 LoCoMo。
- **高扇出只做了免费阶段：** 只测了候选池召回，种子用理想 JEV，干扰消息是改名复用的，类型不一定匹配。
- **另外三种更难的桥接只有设计，没有跑**（见 [docs/BRIDGE_STRESS_DESIGN.md](docs/BRIDGE_STRESS_DESIGN.md)）：
  - 第 1 跳和问题有词面鸿沟；
  - 第 2 跳只用代词或换个说法，不提名字；
  - 多个不同实体同名。
- **最大规模约 26 万 token/段。** 仍比 LongMemEval-M 一类数据集（约 150 万 token）小一个数量级。
- **Judge 偏差没有单独测。** Reader 和 Judge 都是 gpt-4o-mini，存在自评偏差；Mem0 的 judge 也偏宽松。
- **没有跑 Full Context 对照，也没有做时间规则的消融。** SAG 在检索后会用手写规则标注相对时间。
- **植入题由 LLM 生成。** 已经过 8 项自动校验，但仍有同类实体歧义的问题。

## 6. 成本

所有金额都按列表价折算：gpt-4o-mini 输入 \$0.15/M、输出 \$0.60/M；JEV \$0.042/M。不等于实际账单。

| 实验 | 题数 | 花费 | 备注 |
|---|---:|---:|---|
| 试跑 + 主复现 | 106 + 603 | 约 \$1.1 | 主复现 \$0.95，即 \$0.157/100 题：JEV 66%，Reader 30%，Judge 4% |
| 实验 B（换回答 prompt） | 603 | \$0.36 | 只跑 Reader + Judge |
| 阶段 0 | 282 | \$0.023 | 只用于多跳题分类 |
| 阶段 1 | 282×3 + 321 + 20 | \$2.05 | 每题成本不随语料增大：约 \$0.17/100 题 |
| 链式题（植入、校验、运行、回放） | 92×3 + 92×3 | \$1.11 | |
| 高扇出免费阶段 | 46 实体 × 2 种语料 | \$0 | 只做检索，不调 API |
| **小计（3.1–3.6）** | | **约 \$4.66** | |
| 3.7：LongMemEval 向量（text-embedding-3-small） | 32.7 万段文本 | 约 \$3.0 | 含一次中断造成的约 \$1 浪费 |
| 3.7：维基多跳向量、LoCoMo 向量 | | \$0.046 | |
| 3.7：gpt-4o-mini 挑选器试跑 | 68 题 × 2 个候选池 | \$0.53 | |
| **合计** | | **约 \$8.2** | |

构建 / 检索 / 回答三个阶段与 Mem0、Zep、E2-Mem 的成本对比见 [docs/COST_COMPARISON.md](docs/COST_COMPARISON.md)。

---

## 7. 仓库结构与实验记录

```
docs/                         各实验的详细报告（中文）
  RESULTS_2026-12-14.md       主复现
  BASELINE_ALIGNMENT.md       基线对齐分析 + 实验 B
  COST_COMPARISON.md          成本对比
  NOISE_STAGE0.md / NOISE_STAGE1.md   加噪实验
  CHAIN_QUESTIONS.md          链式题：挖掘试点 + 植入方案
  BRIDGE_STRESS_DESIGN.md     桥接压力实验设计：高扇出 / 第 1 跳丢失 / 指代 / 重名
  FANOUT_STAGE0.md            高扇出免费阶段结果
scripts/
  make_question_files.py      生成题目 ID 列表
  summarize.py / compare_runs.py      主复现、实验 B 的统计
  replay_mem0_prompt.py       用 Mem0 回答 prompt 回放（只跑 Reader + Judge）
  classify_multihop.py        多跳题按推理结构分类
  noise_stage0.py             加噪构造 + 零成本候选池分析
  make_noise_data.py          生成加噪数据集
  noise_stage1_report.py      阶段 1 报告
  build_chain_questions.py    从原文挖掘链式题（试点，已放弃）
  plant_chain_questions.py    植入桥接事实，生成链式题和直接题
  chain_report.py             链式题报告
  fanout_stage0.py / fanout_report.py   高扇出：构造、零成本检索、汇总
  probe_relay*.py             relayrouter / JEV 连通性探测
  unpack_results.sh           解压 results/**/run.jsonl.gz
data/
  questions/                  题目 ID 列表（格式 <sample_id>:<qa 序号>）以及多跳题型标签
  mem0_prompts/               Mem0 评测代码中的 prompt（来源 mem0ai/mem0 @ ec1d7a4）
  chain/                      名字池、挖掘试点的中间结果、植入的实体和校验报告、植入后的数据集 locomo10_planted.json
results/
  pilot/  full/               试跑、主复现、实验 B
  noise_stage0/               阶段 0 的逐题记录和汇总
  noise_stage1/               阶段 1：pilot_n9, n3, n5, n9
  chain/                      链式题：n0/n3/n9，以及 *-mem0prompt 回放
  fanout_stage0/  fanout_stage0_n9/   高扇出：逐题逐档的 rows.jsonl、每个实体的插入方案 plans.json、汇总
```

每个 run 目录下有：
- `run.jsonl.gz`：每题一行，包括检索轨迹（JEV 每轮的候选和分数、扩展词）、给 reader 的上下文、回答和判分。体积较大，已 gzip 压缩，运行 `scripts/unpack_results.sh` 解压。
- `requests.jsonl`：每次 API 调用的模型、token 用量和请求哈希。不含 prompt 原文，也不含 key。
- `run.jsonl.manifest.json`：运行配置和身份信息。
- `*.log`：运行日志。

失败后用 `--resume` 补跑过的题，在 run.jsonl 里会同时留有失败行和成功行，统计脚本只取成功行。

## 8. 如何复现

```bash
# 1. 上游代码（固定到我们用的 commit）
git clone https://github.com/Zleap-AI/SAG-Mem-Benchmark upstream/SAG-Mem-Benchmark
git -C upstream/SAG-Mem-Benchmark checkout d72551e648e90575b3ec21d7e77d24891145f9ff
uv venv .venv --python 3.12 && . .venv/bin/activate
pip install -r upstream/SAG-Mem-Benchmark/reproduction/requirements.txt   # 会装上 zleap-sag2 0.4.0

# 2. 数据（LoCoMo，snap-research/locomo）
curl -fL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10.json

# 3. 参照 upstream/SAG-Mem-Benchmark/.env.example 写 .env，填 reader / judge / JEV 的 key 和 base URL（不要提交）

# 4. 主复现（在 upstream/SAG-Mem-Benchmark 目录下运行）
cd upstream/SAG-Mem-Benchmark
python reproduction/run.py --method sag-mem --dataset locomo \
  --questions-file ../../data/questions/mh_temp.json \
  --output ../../results/full/sag-mem/run.jsonl --index-root /dev/shm/sag_idx
cd ../..

# 5. 加噪数据
python scripts/make_noise_data.py 0,3,5,9    # 生成 data/noise/locomo10_n{0,3,5,9}.json
python scripts/make_noise_data.py 0,3,9 data/chain/locomo10_planted.json planted   # 生成 data/noise/planted_n{0,3,9}.json
#    然后在第 4 步的命令里加上 --data-path ../../data/noise/<文件>.json
#    链式题用的题目列表是 data/questions/chain_all.json

# 6. 报告（读的是已保存的结果，不产生费用）
scripts/unpack_results.sh
python scripts/noise_stage1_report.py n3=results/noise_stage1/n3/run.jsonl n9=results/noise_stage1/n9/run.jsonl
python scripts/chain_report.py
python scripts/fanout_stage0.py && python scripts/fanout_report.py                                  # 约 20 分钟
FANOUT_BASE=n9 python scripts/fanout_stage0.py 0,20,100 && python scripts/fanout_report.py n9    # 约 1 小时
```

注意：
- 索引目录建议放在 `/dev/shm`。在 WSL 下，SQLite 建索引比放在磁盘上快约 30 倍。
- 每个脚本开头都写了用法。

## 9. 来源与许可

- **SAG-Mem / SAG2**：[Zleap-AI/SAG-Mem-Benchmark](https://github.com/Zleap-AI/SAG-Mem-Benchmark)（MIT）。本仓库没有包含它的代码，只通过它的 `reproduction/run.py` 运行。
- **E2-Mem 基线数字**：[jianminYa/e2mem](https://github.com/jianminYa/e2mem) @ `ce7391f`。
- **Mem0 prompt 和 judge**：[mem0ai/mem0](https://github.com/mem0ai/mem0) @ `ec1d7a4`（Apache-2.0）。
- **LoCoMo 数据**：[snap-research/locomo](https://github.com/snap-research/locomo)。
  - 本仓库的 `data/chain/locomo10_planted.json`，以及 results 里的检索上下文，都包含 LoCoMo 原文的派生内容，请遵守 LoCoMo 的许可。
  - 原始数据集和加噪数据集都没有放进仓库，可以用上面的脚本重新生成。
- 本仓库自写的脚本和文档：MIT。
