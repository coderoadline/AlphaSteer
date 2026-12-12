# Failure-Driven Residual Refusal Subspace 查新（简版，2026-12-13）

分支 `coderoadline/alphasteer-residual-exp`（基线 trajectory HEAD 1b44f28）。
本文件在任何残差臂生成运行之前写入；试点门见 docs/RESIDUAL_PILOT_PREREG.md，跑后不得改。

## 与已证伪路线的划界（背景结论，不重跑）
- 闭环衰减（DSR 0.459→0.219）、不变零空间 Δ（+0.6pp）、轨迹锚定窗口递减（-0.6pp）、
  B 全程恒定（三变换仍 0）均未过门。共性归因（docs/INVARIANT_PILOT_RESULTS.md、
  docs/TRAJECTORY_PILOT_RESULTS.md）：plain 估计的 R/Δ 在编码通道不对齐。
- 本轮不复刻上述任何一条：靶仍为 R、λ=10、推理仍 prefill 末位一次干预；
  与它们的差别只在 Δ_res 的输入分布（train 失败编码样本的残差子空间）与
  探针门控（仅 prefill 末位判一次、只判编码通道痕迹）。

## 查新（Exa/Tavily 检索，2026-12-13）
| 工作 | 来源 | 与本方法重叠 | 区别 | 级别 |
|---|---|---|---|---|
| CAST 条件 steering | Lee et al. ICLR 2025, arXiv:2409.05907 | 条件向量 c 与行为向量 v，sim(h, proj_c h)>θ 门控拒绝向量；且 condition 只在首个 full pass（prefill）判一次、触发后逐 token 施加 | CAST 判的是「内容类别」（hate/adult 等语义条件）；本方法探针只判「编码通道痕迹」（fail-harmful-encoded vs benign-encoded 的差分方向），不判有害性；干预是 AlphaSteer 矩阵 Δ_res（输入依赖、P 内回归到 R）而非常数向量 v，且只在 prefill 末位施加一次（不逐 token） | PARTIAL（prefill 判一次的门控-shape 已被 CAST 占；判通道而非内容、矩阵算子、单次施加为本轮增量声称范围） |
| AdaSteer | Zhao et al. EMNLP 2025, arXiv:2504.09466 | 拒绝方向 RD + 有害方向 HD 双方向、logistic 回归定系数 λr/λc、逐 token 连续系数 | AdaSteer 判有害性并连续调系数（含 benign 上的 compliance 反推）；本方法二值门只判通道、系数恒定（触发才加 Δ_res，未触发逐字退回开环）、无需 benign 反推项 | PARTIAL |
| SafeSwitch / probe-gated | Han et al. 2025, arXiv:2502.01042 | 线性探针读内部状态、超阈才干预 | SafeSwitch 在解码中监控、干预是替换 LM head；本方法探针在 prefill 末位判一次、干预是残差矩阵 | PARTIAL |
| Steering Beyond the Support（对抗训练模拟越界激活）/ LAT SVD | Chen et al. MLR 2025/26；arXiv:2504.18872 | 用激活差分 SVD/外推构造失败方向子空间再 steering | 对抗训练构造的是模拟越界 jailbreak 激活并学 steering field（训练期）；本方法是推理期固定矩阵：train 真实开环失败样本的 (enc − plain-reject) 残差 SVD top-r 子空间限定输入、P 内回归到 R，无对抗训练、无逐 token 场 | PARTIAL |
| Ball et al. jailbreak vector | arXiv:2406.09289 | 同语义 jailbreak vs plain 差分均值向量、跨攻击迁移 | 差分均值单方向常数向量、逐 token 减去；本方法是子空间限定矩阵回归 + 通道探针门控 + cipher 配对试点头对头 | 弱（差分思想旧） |
| CiFR cipher 残差方向 | arXiv:2508.17158 | cipher 微调下多正交 harm 方向（迭代残差回归 500 方向）+ 探针监测 | 诊断/监测为主，非「失败样本残差子空间限定输入的 Δ_res + 通道门控」防御部署；场景是微调 API | 弱-PARTIAL |
| AGOPNs | AACL 2026 Findings（aclanthology 2026.findings-aacl.91） | 良性零空间 P 内回归矩阵、同 λ 形式，Cipher 94% vs AlphaSteer 63% | 用 RFM/AGOP 提概念方向 r 替代 DIM 的 R；本方法靶仍为仓库 R、不换概念方向，输入限定在失败残差子空间并加通道门；且 AGOPNs 无门控全量施加 | PARTIAL（P 内矩阵回归同形，不得宣称首创；增量只认消融数字） |
| Locating/Steering Refusal Beyond Attention | arXiv:2609.04721 | 线性探针 prefill 判一次（per prompt）、训练含 jailbreak wrapper 防探针学 wrapper | 探针判有害性、写位点为 routing layer；本探针正相反：刻意只判通道痕迹（benign-encoded 为负类），有害性不进门控 | 弱（设计选择相反，特此划界） |

## 结论：PARTIAL COLLISION
「探针门控 steering」「差分/SVD 子空间方向」「P 内矩阵回归」三者各自均已有
原样工作（CAST/AdaSteer/SafeSwitch、Ball/LAT、AlphaSteer/AGOPNs）；不得宣称
首创。本轮唯一可认增量：① 残差子空间由 train 真实开环失败样本（编码激活 −
同语义明文拒绝激活）定义、限定 Δ_res 输入；② 探针只判编码通道痕迹、仅
prefill 判一次、未触发逐字退回开环；③ 在同一 paired pilot 上对 openloop /
纯残差 / canonical+A1 / canonical+残差的头对头门判定。增量只认试点数字。
