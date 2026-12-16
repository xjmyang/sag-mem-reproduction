# 基线对齐分析：Mem0 / E2-Mem / 图结构记忆（2026-12-14）

> 第 0–5 节写于实验前，只做了分析；实验 B 的结果见第 6 节。

## 0. 指标口径

SAG-Mem 的**主指标是 LLM judge**，不是 F1：
- judge prompt 逐字取自 Mem0 公开评测代码中的 `ACCURACY_PROMPT`（见 `src/harness/mem0_judge.py`，固定在 mem0 的 commit `ec1d7a4`）；
- 输出 CORRECT / WRONG，统计二值准确率；
- 论文中 Judge 与 Reader 用同一个模型。

每题也会顺带记录 LoCoMo 官方规则的 F1（`locomo_rule_score`）和 BLEU-1，但论文没有报告这两项。

本次 gpt-4o-mini 运行的三项指标：

| | J | F1 | BLEU-1 |
|---|---:|---:|---:|
| Multi-hop | 76.95 | 28.79 | 17.67 |
| Temporal | 72.90 | 24.62 | 15.64 |

F1 偏低，是因为 SAG 的 Reader 用整句回答，而 E2-Mem 和 Mem0 都要求 5–6 个词的短答案。所以 **F1 和 BLEU-1 不适合拿来做跨系统比较**，下面只比 J。

## 1. 类别口径（重要）

LoCoMo 原生编号：1 = multi-hop（282 题），2 = temporal（321 题），3 = open-domain（96 题），4 = single-hop（841 题），5 = adversarial。SAG-Mem 和 E2-Mem 都用原生口径。我按题数反算过两边的百分比，能整除到具体题数。

**Mem0 论文（arXiv 2504.19413）的类别名和原生编号错位。** 用题数加权去拟合它 Table 2 的 overall J，只有下面这种对应关系能精确吻合，而且 5 个系统全部吻合：

| Mem0 论文写的名字 | 实际对应的原生类别 | 证据：加权算回的 overall J |
|---|---|---|
| single-hop | **类别 1，multi-hop，282 题** | Mem0 66.88、Mem0g 68.44、Zep 65.99、OpenAI 52.90、LangMem 58.11，与论文给出的值完全一致 |
| multi-hop | 类别 3，open-domain，96 题 | |
| open-domain | 类别 4，single-hop，841 题 | |
| temporal | 类别 2，temporal，321 题 | |

如果按名字直接对应原生类别，算出来的 overall 是 62.14、61.36、56.32 等，全部对不上。

**E2-Mem 论文里的 "Zep/Graphiti" 一行，是从 Mem0 论文照抄的 Zep 数字**（F1、BLEU-1、J 逐位相同），但没有纠正上面的类别错位。所以这一行的类别是错位的，它的 overall 56.32 也是按错位口径算出来的；Mem0 论文报的是 65.99。**这一行不能直接复用。**

## 2. 可比数字（原生口径，只列 multi-hop 和 temporal，J %）

| 系统 | 来源 | Multi-hop（类别 1） | Temporal（类别 2） | Reader | Judge | 回答 prompt |
|---|---|---:|---:|---|---|---|
| **SAG-Mem** | 本次复现，单次运行 | **76.95** ±4.9 | 72.90 ±4.9 | 4o-mini | 4o-mini | SAG 通用 prompt，允许回答 "No information available" |
| E2-Mem | E2-Mem 论文 Table 3 | 64.89 | **76.01** | 4o-mini | 4o-mini | 短答案，带针对 LoCoMo 的日期格式规则 |
| Mem0（top30） | E2-Mem 论文，作者重跑 | 53.19 | 52.02 | 4o-mini（推测） | 4o-mini（推测） | 未公开 |
| Mem0 | Mem0 论文 Table 1，已按上表纠正类别 | 67.13 | 55.51 | 4o-mini | "更强的 LLM"，未写明 | 5–6 词，要求把相对时间换算成具体日期 |
| **Mem0g（图）** | 同上 | 65.71 | 58.13 | 4o-mini | 同上 | 同上，并附加图关系 |
| **Zep（图）** | 同上（这是 Mem0 团队跑的竞品数字） | 61.70 | 49.31 | 4o-mini | 同上 | 同上 |
| Full context | Mem0 论文只给了 overall 72.90 | – | – | 4o-mini | 同上 | 同上 |
| SAG 论文里的 Mem0 | SAG 论文 Table 3，Qwen 配置 | 59.92 | 71.65 | Qwen3.6 | Qwen3.6 | SAG 通用 prompt |

## 3. 逐个系统看对齐程度

### E2-Mem：大部分对齐，可以复用论文数字

| 维度 | 是否对齐 | 说明 |
|---|---|---|
| 数据 | ✅ | `locomo10.json` 的 SHA-256 一致；原生类别编号；只用文本 |
| Reader / Judge 模型 | ✅ | 都是 gpt-4o-mini，temperature 0 |
| Judge prompt | ✅ | 都是 Mem0 的 ACCURACY_PROMPT，只有引号字符不同 |
| 运行次数 | ✅ | 都是单次运行。E2-Mem 作者从零重跑过一次，overall J 为 73.70，论文值 74.09，相差 0.4 |
| **回答 prompt** | ❌ | E2-Mem 的 prompt 针对 LoCoMo 调过：短答案、"The Friday before 15 July 2023" 这种和 LoCoMo 标准答案同格式的日期写法、把相对时间换算成具体日期。SAG 用的是通用 prompt，还带拒答选项。这个差异对 temporal 影响最大：SAG 有 55 道 temporal 题证据已检索到，却回答了 "No information available" |
| 检索预算 | ≈ | E2-Mem 每题上下文约 2.9k token，SAG 约 3.4k token，接近 |

**结论：** 可以直接复用 E2-Mem 的论文数字。但 temporal 上 76.01 对 72.90 的差距（3.1 分，在置信区间内）**主要受回答 prompt 影响，不能归到记忆结构上。**

### Mem0：两个来源都不完全对齐，差异很大

- **Mem0 论文的数字：** 类别可以纠正；但 judge 模型没写明（只说是"更强的 LLM"），而且是 10 次运行的均值。
- **E2-Mem 论文重跑的数字：** judge 和我们对齐，但 Mem0 的版本、配置、回答 prompt 都没有公开。
- 两个来源在 multi-hop 上相差 14 分（67.13 对 53.19），说明 Mem0 的数字对配置非常敏感。

**决定（2026-12-14，用户确认）：** Mem0 基线**直接复用 E2-Mem 论文里的重跑数字**（multi-hop 53.19、temporal 52.02），不再自己重跑（实验 C 取消）。理由：它的 judge、类别编号、回答模型都和我们一致。Mem0 原论文的 67.13 / 55.51 只作为参考上限列出，并注明 judge 模型未写明、取 10 次运行的均值。

### 图结构记忆：建议用 Mem0g，Zep 只作参考

- **Mem0g**：和 Mem0 同一篇论文、同一套流程，类别可以纠正。对齐程度和"Mem0 论文的数字"一样（judge 未写明，10 次均值），**可以复用，但要注明这些前提**。
- **Zep**：数字是 Mem0 团队跑的竞品结果，不是 Zep 自己报的；**E2-Mem 论文里那一行类别错位，不能用。**
- 如果要严格对齐，需要自己部署 Neo4j，再跑 Mem0g 或 Graphiti，工程量明显大于跑 Mem0。

## 4. 从现有数字能得出的初步判断

- **Multi-hop：** SAG-Mem 76.95，比同样用 gpt-4o-mini 的最好结果（Mem0 67.13、Mem0g 65.71、E2-Mem 64.89）高约 10 分，超过置信区间。这一点目前看是**亮眼的**。不过 SAG 存的是原文，本质上更接近 full context，而 gpt-4o-mini 下 full context 的分类别分数，现有来源里都没有。
- **Temporal：** SAG-Mem 72.90，和 E2-Mem 的 76.01 没有显著差异，高于 Mem0 和 Mem0g。考虑到回答 prompt 的差异，**目前看不出它在 temporal 上有明显优势**。

## 5. 待决定的后续实验（都还没执行）

| 编号 | 实验 | 目的 | 估计花费 |
|---|---|---|---|
| A | 用 gpt-4o-mini 在同样 603 题上跑 Full Context，使用 SAG 的回答 prompt 和 judge（仓库自带） | 补上缺失的"同 Reader 上界"，这是判断 SAG multi-hop 优势是否亮眼的关键 | ≈\$3 |
| B | 复用 SAG 已缓存的检索结果，只把回答 prompt 换成 Mem0 论文附录里的公开 prompt（短答案，换算相对时间），重新跑 Reader 和 Judge | 去掉回答 prompt 这个干扰，看 temporal 的拒答问题能否消除，并让 F1 可比 | **已完成**，实际花费 \$0.36，没有改上游代码，见第 6 节 |
| ~~C~~ | ~~自己重跑 Mem0 开源版~~ | 已取消：Mem0 直接复用 E2-Mem 论文的重跑数字 | – |
| D | 自己重跑 Mem0g 或 Graphiti | 得到一个严格对齐的图记忆数字 | ≈\$3–5，需要部署 Neo4j |

建议顺序：B → A，之后再决定要不要做 C 和 D。

## 6. 实验 B 结果：换成 Mem0 公开回答 prompt（2026-12-14）

**做法**
- 检索结果没有重跑：用上游自带的"校验后回放"，逐题核对缓存上下文的哈希，新增的检索调用和 embedding 调用都是 0。
- 只替换了 Reader 这一步：用 Mem0 评测代码（commit `ec1d7a4`）里的 `ANSWER_PROMPT_ZEP`，调用方式也照它，整段 prompt 作为一条 system 消息，temperature 0。选这个版本，是因为它只接收一整块上下文，和 SAG 返回的混合说话人原文块形状一致；Mem0 自己的 `ANSWER_PROMPT` 要求按说话人拆开记忆。
- Judge 不变，仍是 Mem0 的 ACCURACY_PROMPT，判分模型是 gpt-4o-mini。
- 上游代码没有修改，替换通过包装脚本完成：`scripts/replay_mem0_prompt.py`。
- 结果文件：`results/full/sag-mem-mem0prompt/run.jsonl`，说明文件 `experiment_b.json`。对比脚本：`scripts/compare_runs.py`。
- 603/603 题都成功（第一次有 3 题网络失败，用 `--resume` 补跑）。Reader + Judge 按列表价花费 \$0.357（\$0.059/100 题）。

**同一批检索结果，两种回答 prompt 的对比（J % ± 95% CI）**

| | SAG 原回答 prompt | Mem0 公开回答 prompt | 翻转（对→错 / 错→对） | McNemar p |
|---|---:|---:|---:|---:|
| multi-hop（282） | 76.95 ±4.9 | 73.05 ±5.2 | 40 / 29 | 0.23 |
| temporal（321） | 72.90 ±4.9 | **83.80** ±4.0 | 12 / 47 | <0.0001 |
| 合计（603） | 74.79 | 78.77 | 52 / 76 | 0.04 |

| | F1 原 → 新 | BLEU-1 原 → 新 | 回答"没有信息"的题数 原 → 新 | 平均回答词数 原 → 新 |
|---|---|---|---|---|
| multi-hop | 28.8 → 42.7 | 17.7 → 32.4 | 44 → 2 | 16.6 → 4.2 |
| temporal | 24.6 → 52.5 | 15.6 → 51.0 | 65 → 1 | 10.4 → 3.0 |

**解读**
- **Temporal +10.9 分，主要来自不再拒答。** 原来 65 题回答"没有信息"，现在只剩 1 题，这和第 4 节的诊断一致：原来的错误大多是回答模型过度拒答，不是检索没找到。
- **Multi-hop −3.9 分，统计上不显著（p=0.23）。** 主要原因是"5–6 个词"的限制会截断列举型答案。例如金标准是 "pottery, camping, painting, swimming" 时，新回答只列了 4 项且混入了错项；原来的长句回答更容易覆盖到金标准。
- **F1 和 BLEU-1 现在可以和 E2-Mem、Mem0 比了**，因为它们也都是短答案。

**更新后的对比表（原生类别，回答模型都是 gpt-4o-mini，J %）**

| 系统 | 回答 prompt | Multi-hop | Temporal | 来源 |
|---|---|---:|---:|---|
| **SAG-Mem** | Mem0 公开 prompt | **73.05** | **83.80** | 本次实验 B |
| SAG-Mem | SAG 自带 prompt | 76.95 | 72.90 | 本次完整复现 |
| E2-Mem | 专门按 LoCoMo 调过的 prompt | 64.89 | 76.01 | E2-Mem 论文 |
| Mem0（基线，已定） | 未公开 | 53.19 | 52.02 | E2-Mem 论文重跑 |
| Mem0g（图） | Mem0 公开 prompt（图版本） | 65.71 | 58.13 | Mem0 论文，已纠正类别 |
| Mem0（仅参考） | Mem0 公开 prompt | 67.13 | 55.51 | Mem0 论文，已纠正类别；judge 未写明，10 次均值 |
| SAG-Mem 论文 | SAG 自带 prompt，Qwen3.6 | 75.89 | 79.44 | SAG 论文 |

- 和 E2-Mem 的差距（独立样本双比例 z 检验，近似）：
  - multi-hop +8.2，p≈0.04；
  - temporal +7.8，p≈0.01。
- 和 Mem0g 的差距：
  - multi-hop +7.3，p≈0.06；
  - temporal +25.7，p<0.0001。
- **只取每类各自更高的那个 prompt 会构成挑选**，所以对外报告应固定用一个 prompt。建议用 Mem0 公开 prompt 这一行：Mem0 和 Mem0g 用的就是同一类回答 prompt，可比性最好。

**结论更新**
- 在同一个回答模型（gpt-4o-mini）和同一个 judge 下，SAG-Mem 在两类问题上都高于 E2-Mem、Mem0 和 Mem0g：multi-hop 高约 7–20 分，temporal 高约 8–32 分。**目前看指标是亮眼的。**
- 我们这次的 temporal（83.80）还高于 SAG 论文自己用 Qwen 报的 79.44。

**仍待核实的两点**
- **还没有 Full Context 对照**（实验 A）。SAG 存的是原文，需要确认它的优势不只是"把原文喂给模型"带来的。
- **SAG 在检索后会用手写的词汇规则标注相对时间**，例如把 "last week" 标成具体日期区间。temporal 的提升里有多少来自这些规则，上游自带的 temporal 消融实验（raw / normalized 两种条件）可以量化，只需要重跑回答和判分，花费很低。
