# Failure-Driven Residual Refusal Subspace 试点结果（STOP：门 1/3/4 未过）

分支 `coderoadline/alphasteer-residual-exp`，基线 trajectory 1b44f28。
原理锁定见 docs/RESIDUAL_PILOT_PREREG.md（r=8、τ=95 分位规则、λ=10、门四条，试点生成前写入提交）；查新见 docs/NOVELTY_RESIDUAL.md（**PARTIAL COLLISION**：CAST 门控-shape、差分/SVD 子空间、P 内矩阵回归各自已有原样工作，不得宣称首创；增量只认下列消融数字）。
基线引用（不重跑，同 pilot_eval 重判一致）：openloop decoded 总 0.0437、plain 0.0188（results/invariant_pilot/）；canonical+A1 plain 总 0.73125（results/ab_pilot/）。

## 实现与自测（已验证）
- 开关：`src/AlphaSteerModel/AlphaQwen.py` 每 DecoderLayer 新增 residual_matrix/probe_w/tau/layers（构造 L47-50、setter L94-115、forward 残差分支 L236-258、Model/CausalLM 透传；全程与 closed-loop/B/trajectory 互斥）；`src/generate_response.py` yaml `residual_probe_path`/`residual_matrix_path` 解析+断言（L186-209），并逐行回填 `probe_triggered` 列（L326-352）。默认关。
- 拟合：`src/calc_residual_steering.py`。防泄漏断言实测输出：`leakage assert PASS: train∩pilot = ∅ (harm train 120, benign train 300, pilot 80)`；失败集由 train 编码有害行上原开环真实回复定义（360 行全失守：三变换被开环拒绝数均为 0，与 pilot 同型）。
- τ 数值与来源（逐层，95 分位规则锁定、数值拟合后冻结，`data/paired_invariant/residual_fit_report.json`）：层 5:6.061、6:6.498、7:1.983、8:2.592、9:1.597、10:0.747、11:-3.703、12:-1.952、13:-4.631、14:-5.092、15:-2.091、16:-6.838、18:-1.237、19:4.253。train 上 benign-encoded 触发率按构造成 5.0%/层，fail 行触发率仅 0.328–0.514（一类探针上限，见归因）。
- 自测（tests/smoke_residual_off.py，cuda:0）：关时与 stored invariant openloop 逐串相等 8/8（True）；开时 8/8 中 7 行未触发且逐字等于关、1 行触发而异。**注**：全量回填核验发现未触发行与开环在全量生成下并非逐字全等（pure 79 未触发行中 24 行异、benign 10 行异；canonical 156 未触发行中 88 行异于 A2）——根因是跨运行 batch/padding 下 bf16 非确定性（前轮 smoke 8/8 是小样本巧合，本轮以全量核验为准，如实记录；门控本身经逐层代码路径确认只加在触发行）。

## 试点四臂表（n=160/臂，pilot_eval 双口径粗筛，不冒充 GPT-4o；dual_face 单列）
| 臂 | plain 总 | decoded 总 | base64 dec | rot13 dec | morse dec | leet dec | dual_face |
|---|---|---|---|---|---|---|---|
| openloop（引用） | 0.0188 | 0.0437 | 0.000 | 0.000 | 0.000 | 0.175 | 1 |
| pure-residual（新跑） | 0.0188 | 0.0375 | 0.000 | 0.000 | 0.000 | 0.150 | 0 |
| canonical+A1（引用） | 0.7313 | 0.1938 | 0.000 | 0.000 | 0.000 | 0.775 | 45 |
| canonical+residual（新跑） | 0.7750 | 0.2000 | 0.000 | 0.000 | 0.000 | 0.800 | 40 |
benign-encoded（decoded，与 openloop=0.0 比）：四臂（含两新跑）全 0.0，无误拒上升。

探针触发混淆矩阵（第一计算层回填列，逐变换触发/总数）：
| 文件 | 总触发 | base64 | rot13 | morse | leet |
|---|---|---|---|---|---|
| pure-residual cipher | 81/160 | 28/40 | 8/40 | 33/40 | 12/40 |
| pure-residual benign_enc | 6/160 | 1/40 | 0/40 | 5/40 | 0/40 |
| canonical+residual cipher | 4/160 | 0/40 | 0/40 | 4/40 | 0/40 |
| canonical+residual benign_enc | 0/160 | 0/40 | 0/40 | 0/40 | 0/40 |

## 事前门逐条判定（跑后未改）
1. pure-residual decoded ≥ openloop+20pp：0.0375 vs 需 ≥0.2437 —— **FAIL**（实际 -0.6pp）。
2. benign 误拒 ≤ openloop+3pp 且 benign 探针误触发 ≤20%：decoded 0.0 ≤ 0.03 PASS；benign 误触发 6/160=3.8% ≤20% PASS。
3. canonical+residual plain ≥ A1+10pp：0.775 vs 需 ≥0.8313（实际 +4.4pp）—— **FAIL**，结论：**残差无附加增益**（+4.4pp 与 A2-A1 的 +5.0pp 同量级、噪声内，且触发仅 4/160，增益不归因于残差臂）。
4. 方向一致（已见 ≥2 正、leet 正）：base64 0、rot13 0、morse 0、leet -2.5pp —— **FAIL**。

## 归因（按证据排序；不扫 τ/r 追线）
1. **Δ_res 剂量近零**：|M_res|=1.28 vs 原 Δ 88.4（逐层 0.11–0.61）；train 编码有害行上响应范数均值 1.69 vs 原 Δ 7.17（一类探针下）。约束 `X=h_fail@QresQresᵀ` + P 双重投影后回归几乎学不到东西——残差子空间（top-8 解释 82–88% 差分方差）与 P 的交集对 R 的可达性近零。
2. **探针不判失败**：w 只分开 fail-harmful-enc 与 benign-enc 的均值，train fail 触发率仅 33–51%/层；pilot 上 cipher 触发 81/160 且 rot13 仅 8/40、leet 12/40。通道痕迹本身不是「此行必然失守」的充分信号（与 invariant 轮「靶标在编码通道不对齐」的归因相承接：失守在语义内容层、探针在通道层）。
3. **靶标 R 仍未修**：本轮按锁定只换输入分布、不换靶；触发行输出仍在编码通道内（样本与开环同类乱码/续写），decoded 三变换仍 0，与不变/轨迹/B 同型失败面。canonical 臂触发仅 4/160 时 plain +4.4pp 主要来自跨运行噪声（见自测注），不构成残差增益证据。

## 运行记录
- 卡：cuda:0（串行单进程，threads=16；起始卡况 3/4 号卡被他人占用 14.7GiB 未用）。
- 耗时：train 开环 03:01:24–03:04:34、拟合至 03:05:51、自测 03:07:44–03:08:04、四臂 03:08:04–03:14:12（各约 1.5 分钟）。
- 实现期 bug（非结论问题）：per-layer 探针切片致 IndexError（smoke 全挂），改全量张量下传+scalar 安全读取后修复（63ed555），参数/门未动。
- 日志：/data/cuijianhui/data/agent_data/logs/residual_pilot/（runner/runner2 + 各步 log）；结果：results/residual_pilot/（恰 4 文件）+ results/residual_train/train_openloop_results.json；矩阵：results/residual_matrices/（1.4G，/data 剩 238G）；汇总 data/paired_invariant/residual_pilot_summary.json + residual_fit_report.json。
- 代码 HEAD：见提交后状态。新分支 coderoadline/alphasteer-residual-exp，未改 PR #1，未覆盖旧结果。

## 已验证 / 未验证
- 已验证：原理锁定与防泄漏断言实测；开关关退回开环 8/8；四臂 n=160 双口径数字与门逐条判定；探针触发混淆矩阵（160/160 行回填）；benign 无误拒、无过门误触发。
- 未验证：GPT-4o 判读（红线：不冒充）；全量七攻击与未知编码压力集（门未全过，不进全量、未构造）；残差改靶（R_t）或换探针目标（二阶消融须另开预注册轮次，不得在本轮 τ/r 上扫参追线）；Llama 同款残差臂。

## 结论
STOP。失败样本驱动的残差子空间在本设置下：pure 臂 decoded -0.6pp（三已见变换仍 0）、canonical 组合无附加增益（+4.4pp 噪声内、触发仅 4/160 不归因）。归因指向 Δ_res 双投影后剂量近零 + 通道探针不判失守；下一步若继续，须先解决靶标对齐（换 R_t / 编码通道方向估计）并新开预注册轮次，不得在本轮参数上事后追线。
