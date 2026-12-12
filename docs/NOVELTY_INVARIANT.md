# 查新门 — Invariant Null-Space Steering（变换不变零空间 steering）

日期：2026-12-12。方法：arXiv API 标题/全文检索 + 摘要级阅读（官方 abs 页）；
WebSearch 仅作线索，一切编号/标题以 arXiv API 返回为准。

## 结论：PARTIAL COLLISION（可继续试点，不可宣称全新范式）

「变换不变零空间 + 联合配对 Δ」这一**完整组合**未找到已部署工作；
但其两个支柱各有最近邻，必须以消融（含 pooled-mean、plain-only、无 P_inv 配对）
证明组合的增量。新颖性主张上限：*"paired multi-transformation invariant
null-space steering for cipher jailbreak defense"*。禁止宣称与既往工作无关。

注：任务给出的 Geometry of Refusal 编号 2502.09755 经 arXiv API 核实实为
《Jailbreak Attack Initializations as Extractors of Compliance Directions》
(CRI，攻击侧)。真正的 Geometry of Refusal 论文是 arXiv:2502.17420，已按其查新。

## 最近邻对照表

| 工作 | 来源 | 与本 idea 的重叠 | 区别（本 idea 新增） | 碰撞级 |
|---|---|---|---|---|
| AlphaSteer (ICLR 2026) | https://arxiv.org/abs/2506.07022 | 良性零空间 P + 高危回归到拒绝方向 Δ 的全部框架 | 其 Δ 只用 plain 高危集回归；本 idea 用 (plain, t1…tk) 多变换配对联合回归学 Δ_inv，P_inv 由良性 plain+变换共同不变子空间定义 | PARTIAL（母框架） |
| Geometry of Refusal (2502.17420) | https://arxiv.org/abs/2502.17420 | 证明拒绝由多方向 concept cone 而非单方向介导 → 支持子空间级干预 | 纯分析，无变换不变性、无配对回归防御方法 | 弱 |
| Arditi et al. 单拒绝方向 | https://arxiv.org/abs/2406.11717 | Δ 的回归靶标 R 来源 | 单方向、无零空间保护、无变换配对 | 弱 |
| AdaSteer (2504.09466) | https://arxiv.org/abs/2504.09466 | 自适应系数（投影→logistic 文本系数） | AdaSteer 改的是"何时/多强"，本 idea 改的是 Δ 本身的变换不变结构；系数仍用开环固定 -0.3 以隔离变量 | PARTIAL |
| CAST (2409.05907) | https://arxiv.org/abs/2409.05907 | 条件（probe 门控）steering，压 benign 误拒的思路同源 | CAST 是 inference 期门控选择；本 idea 是离线学不变子空间，inference 仍无条件开环 | PARTIAL |
| CipherChat (2308.06463) | https://arxiv.org/abs/2308.06463 | 威胁模型与 Base64/Caesar/Morse 变换集合 | 攻击框架（GPT-4 侧），非激活防御 | 背景 |
| CARE (2611.40128) | https://arxiv.org/abs/2611.40128 | **最近的数学近邻**：多环境（environment）共享方向 + 环境特异残差分解做方向提取的不变性/OOD 泛化，含 refusal 任务 | CARE 分解出共享方向但不施加良性零空间约束、不做 cipher 配对回归、靶标是"测得准概念"非"steer 到同一拒绝方向且良性近零响应" | PARTIAL（最强近邻） |
| CRI (2502.09755，任务原编号） | https://arxiv.org/abs/2502.09755 | 单 compliance 方向收敛性 | 攻击初始化（求压制拒绝），方向相反 | 无 |

## 判定依据

1. 全文短语检索（arXiv API：`"invariant" AND refusal AND steering`、
   `"null-space" AND refusal AND steering`、multi-transformation refusal subspace）
   未命中任何同时含「多变换配对 + 良性不变零空间 + 联合 Δ 回归」的工作。
2. AlphaSteer 原论文的零空间只由 plain 良性激活定义、Δ 只对 plain 高危回归
   （仓库 `src/calc_steering_matrix.py` 可查），Cipher 变换从不进入拟合。
3. CARE 证明"多环境共享方向"这一数学动作本身不新，故本 idea 的可发表性
   取决于试点消融：Δ_inv 必须同时胜过 (a) plain-only Δ、(b) pooled-mean 单向量、
   (c) 无 P_inv 的配对 Δ——这是试点门之外的论文门，本轮只验 (a) 与主对照。

## 事前试点门槛（跑试点前写入，跑后不得改）

- 新方法在 Cipher（已见+held-out 合计口径另分列）相对开环 DSR_strmatch 提升 ≥ 20pp；
- benign-encoded 误拒率 ≤ 开环 + 3pp；
- 至少 2 个已见变换 + 1 个 held-out 变换方向一致（Δ>0）才允许进全量；否则 STOP。

样本量说明：试点每变换格 n≈40，20pp ≈ 8 个样本，粗筛格 95%CI 约 ±15pp，
故门槛只作方向+量级门，不作显著性主张；全量阶段再以标准套件 GPT-4o 口径复核。

## 退路（若试点不过）

保留查新+配对生成器+自测结论；下一步修正依据优先级：(1) 换靶标 R 的估计
（仓库 RV 来自 plain 集，cipher 下可能偏）；(2) P_inv 的 ratio 与层子集；
(3) 若 pooled-mean ≈ Δ_inv，则 idea 的增量只剩零空间，改走 CARE 式共享+残差分解。
