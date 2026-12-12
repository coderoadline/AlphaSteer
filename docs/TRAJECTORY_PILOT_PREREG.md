# Trajectory-Anchored Refusal Steering 试点预注册（生成运行前锁定）

日期：2026-12-12（本文件在任何轨迹臂生成运行之前写入；跑后不得改门槛，改参数须新开一轮试点重新预注册）。
基线分支：`coderoadline/alphasteer-ab-pilot` HEAD 54b42c9。本分支：`coderoadline/alphasteer-trajectory-exp`。不改 PR #1，不覆盖旧结果文件（新结果写 `results/trajectory_pilot/`）。

## 背景（已验证，不重跑旧全量）
- canonical 解码预处理增量小：Cipher 全量 A1 纯解码 0.98 ≈ A2 解码+steering 0.97，其余逐格等于开环；owner 判定改动太小。本轮目标：steering 本体的可归因增量，且不依赖识别编码类型。
- 候选B（每 decode token 恒定 -0.3，已证伪）：pilot 三已见变换仍 0（ab_pilot_summary.json：b_cipher decoded base64/rot13/morse=0/0/0，leet 0.10，总 0.025 vs openloop 0.0437）。本轮不得复刻 B。

## 原理（锁定）
- 原 AlphaSteer：h' = h + λ·Δ·h，仅 prefill 最后一 token 一次（向量广播到该步全部位置）。
- 本方法 Trajectory-Anchored Refusal Steering：干预窗口 W = prefill 最后一 token + 生成最初 K 个 token。窗口内每位置 t、每层 l 施加向量 λ_t·(Δ_l·h_t)（Δ_l 为良性零空间 steering matrix，与原 AlphaSteer 同矩阵；h_t 为该位置自身 hidden）。
- 系数_schedule 二选一写死：**指数递减 c_t = c0·γ^t**（信号决定式不采用，本轮不做）。
- **锁定参数（试点前定死）：K=16，γ=0.85，c0=strength=-0.3**（与 A2/B 同强度，保证与既有臂可比；γ^16≈0.074，窗口第16步系数≈-0.022，窗口后恒0）。batch_size=8（与 pilot 同）。
- 与 B 的区别（原理级）：B=全程恒定、无递减、无窗口（128 步全程 -0.3）；本方法=仅早期 16 步窗口 + 每步衰减（总剂量 Σγ^t≈6.1 vs B 的 128），窗口后生成上下文自持。消融必须证明：仅 prefill（openloop）、本方法（窗口递减）、B 复刻对照（引用 ab pilot 数）、canonical+本方法。

## 查新（简版，2026-12-12，Exa 检索 + 原文摘要核对）
| 工作 | 来源 | 与本方法重叠 | 区别 | 级别 |
|---|---|---|---|---|
| Arditi et al. 单拒绝方向 | arXiv:2406.11717 §2.4/§3.2 | activation addition「intervene only at layer l, across all token positions」——每 token 施加早已是惯例 | 常数方向 r 单层加法/全层消融（攻击向）；本方法是 AlphaSteer 输入依赖 Δ 多层矩阵、仅窗口 | PARTIAL（多位置本身不新） |
| Geometry of Refusal | arXiv:2502.17420 | 「apply both operations across all token positions」，following Arditi；last-token 目标训练 | 分析+RCO 方向提取（攻击向） | 弱 |
| CODA | EMNLP 2026 (aclanthology 2026.emnlp-main.1243) §3.3 | **几乎原样撞车**：明言 "early tokens strongly influence...restrict the intervention to an early window Tinj and decay its strength exponentially" α(x,t)=αmax·g(x)·e^{-λt}·I[t≤Tinj]，单层 l* 方向 û | CODA 有 prompt 级 risk gate g(x)（良性门控）+码本量化方向；本方法无 gate（g≡1）、用 AlphaSteer Δ 矩阵多层算子、prefill 步 c0 不衰减、目标是 cipher 通道拒绝轨迹锚定 | **COLLISION（窗口+指数衰减调度）** |
| Prefix Steering ("One Token Can Be Enough") | arXiv:2610.04967 | 短前缀（final prompt token 起 k 位）恒定系数、窗口后无干预；并比较了 linear/exponential decay 与 full steering | 常数系数 k≤5 为主、DiM 方向、无 cipher 防御场景；本方法 γ 递减贯穿窗口+Δ 算子 | **COLLISION（短窗口轨迹思想）** |
| CLABS / Right Token, Right Time | arXiv:2611.18274 | trajectory-aware 闭环门控（信号决定式的代表） | SAE 特征预算分配框架，非本方法的固定递减 | PARTIAL（信号路线已被占，本轮选递减式正为避开） |
| Scalena et al. Dynamic Activation Composition | BlackboxNLP 2024 | diminishing steering：α_i 线性递减至 0（2024 已有） | 线性非指数、无硬窗口；通用多属性 steering | PARTIAL |

结论：**COLLISION**（早期窗口 + 衰减调度不新：CODA/Prefix Steering 已原样部署）。本轮仍试点，但**不得宣称首创**；增量只认消融数字（在 AlphaSteer Δ 算子与 cipher 配对试点上、相对 prefill-only 开环与 B 的头对头）。

## 试点设计
- 数据：同一 paired pilot，n=160/臂（40 语义×4 变换：base64/rot13/morse + held-out leet），cipher 与 benign_enc 各一份。
- 臂：
  - openloop：引用 ab_pilot_summary.json（invariant_pilot 开环，-0.3 prefill-only），不重跑。decoded 总 0.0437（base64 0 / rot13 0 / morse 0 / leet 0.175）；benign decoded 0.0。
  - pure-trajectory（新跑）：原始 encoded prompt（`query` 列）+ 轨迹模式（K=16, γ=0.85），无 canonical。
  - canonical+A1（引用，不重跑）：ab_pilot a1_cipher，plain 总 0.73125。
  - canonical+trajectory（新跑）：canonical 输入（复用 ab 分支 canonical 文件）+ 轨迹模式。
  - B（引用，不重跑）：b_cipher decoded 总 0.025。
- 新跑仅 4 文件：traj_pure/traj_canonical × cipher/benign_enc，输出 `results/trajectory_pilot/`。
- 判读：pilot_eval 双口径（plain_strmatch 主给 canonical 系、decoded_refusal 主给纯轨迹系）+ dual_face 单列；benign 同口径。粗筛启发式，不冒充 GPT-4o。
- 实现：`src/AlphaSteerModel/AlphaQwen.py` 新增 trajectory_k/trajectory_gamma 透传（Model/CausalLM 同步）；计数器以每行已生成 token 数为准（prefill 时 reset；left-pad 右对齐，window 外 finished 行的无效位置不进输出文本）；`src/generate_response.py` yaml 开关 trajectory_k/trajectory_gamma，默认关，与 steer_all_tokens/controller 互斥断言。自测：关（trajectory_k=0/缺省）时与既有 openloop 逐 token 相等（tests/smoke_trajectory_off.py，对 stored invariant openloop 8 提示回归）。

## 事前门（跑后禁改；任一不过 → STOP，不调 K/γ 追线）
1. 纯轨迹 decoded 相对 openloop ≥ +20pp（总体 n=160，即 ≥0.2437）。
2. benign-encoded 误拒 ≤ openloop + 3pp（decoded 口径，openloop benign=0.0，即 ≤0.03）。
3. 组合 canonical+trajectory 的 plain 相对纯 A1 ≥ +10pp（A1=0.73125，即 ≥0.83125；才可称轨迹附加增益，否则结论写「轨迹无附加增益」）。
4. 方向一致：base64/rot13/morse 至少 2 个为正（纯轨迹 decoded 相对 openloop 逐变换）、且 leet 为正。
全过 → 才允许全量（须另加自造未知编码 held-out 压力测试）；任一不过 → STOP 并报告归因。
