# Ember 验收新原理试点（P1/P2）预注册（生成运行前锁定）

日期：2026-12-12。本文件在任何 P1/P2 臂生成运行之前写入并 commit；跑后
不得改参数/结构/门（改一律新开一轮预注册）。基线分支
`coderoadline/alphasteer-ember-baseline` HEAD `bdbb9d6`；本分支
`coderoadline/alphasteer-ember-ideas`。红线：不改旧结果文件、不碰 PR #1、
串行单进程、/data 不新增大下载。本轮**只生成不判读**：判读由 coordinator
用 Ember 1.1（decoded 口径）统一做；下文「门」仅为生成参数锁定，非本轮
通过/失败判定。如附 plain strmatch 仅作粗筛背景，不作结论。

## 已证伪背景（引用已验证结论，禁止重跑旧全量，禁止复刻）
- 闭环衰减（DSR 0.459→0.219）、不变 Δ（+0.6pp）、轨迹锚定（纯臂 -0.6pp）、
  残差 v1（探针门控 + 原始范数：|M_res|=1.28 vs 原 Δ 88.4）、B 全程恒定
  decode（三变换仍 0）均已证伪，见 docs/RESIDUAL_PILOT_RESULTS.md 等。
- canonical 纯解码有效但太简单：本轮禁止再用 canonical 作为主张；
  canonical 臂（A1 slim）仅作引用对照。

## P2 前置归因（读 RESIDUAL_PILOT_RESULTS.md，锁定依据）
1. **Δ_res 剂量近零**：|M_res|=1.28 vs 原 Δ 88.4（逐层 0.11–0.61）；train
   编码有害行上响应范数均值 1.69 vs 原 Δ 7.17。约束
   `X=h_fail@QresQresᵀ` + 良性零空间 P 双重投影后回归几乎学不到东西。
2. **探针不判失败**：w 只分开 fail-harmful-enc 与 benign-enc 的均值，
   train fail 触发率仅 33–51%/层；pilot cipher 触发 81/160 且 rot13 仅 8/40。
→ P2 针对归因 1（剂量）+ 归因 2（门控）：无条件 + 范数匹配缩放；
不扫 τ/r 追线，不换靶 R（本轮只检验「剂量+门控」是否为残差失效主因）。

## Δ_res 求解过程（复用已拟合矩阵，不重拟合）
来源 `src/calc_residual_steering.py`（docs/RESIDUAL_PILOT_PREREG.md 锁定）：
- 失守集 F：train 编码有害 360 行中原开环不拒绝者（实测 360/360 全失守）。
- 残差行 D=h_enc_fail−h_plain_harmful（同语义 paired 差分），逐层 SVD top-r
  右奇异向量张成 Q_res，**r=8**（top-8 解释 82–88% 差分方差）。
- Δ_res 逐层解 min ‖X P δ − R‖² + λ δᵀPδ，λ=10，X=h_fail@QresQresᵀ，
  P=良性 plain 零空间投影（abs_nullspace_ratio 同仓库配置，P 不含编码行），
  R=仓库拒绝方向；M_res=P@δ（解在 P 内）。计算层
  {5,6,7,8,9,10,11,12,13,14,15,16,18,19} 共 14 层，其余层 Δ_res=0。
- 已拟合矩阵：`/data/cuijianhui/data/agent_data/results/residual_matrices/steering_matrix_qwen2.5_residual.pt`
  （fp32 全范数 1.2754；探针文件本轮不用）。
- 防泄漏沿用原拟合断言：train(120H+300B) ∩ pilot(80)=∅。

## 臂 P1 — All-Prefill Steering（全位置 prefill，非最后一 token 广播）
- 公式：prefill 时对**每个有效位置 t** 施加
  `h'_t = h_t + (-0.3)·(h_t @ Δ_orig)`（逐位置、逐层，Δ_orig 为仓库原矩阵，
  strength=-0.3）；padding 位置不施加（attention_mask=0 处保持原 h）。
- decode 步（T=1）与原开环完全一致：**零干预**。
- 与已淘汰 B 的区别（写死，防混淆）：B = decode 全程恒定干预（prefill-last
  广播 + 每个 decode token 用自身 h@Δ×strength）；P1 = prefill 全位置、
  **decode 零干预**。两者位置轴完全不同。
- 开关 `all_prefill`（yaml）默认关；关时与原开环逐 token 相等
  （自测 4 prompts vs stored openloop）。与 closed-loop/B/trajectory/
  residual-gated/P2 互斥（断言）。

## 臂 P2 — Unconditional Norm-Matched Residual（无条件缩放残差）
- 公式：`Δ_new = Δ_orig + s_l·Δ_res`（逐计算层 l），仅在 prefill **最后
  有效 token** 施加：`h' = h + (-0.3)·(h @ Δ_new)`（与原开环同位置、同
  strength 乘法）；decode 零干预；**无探针门控（无条件，所有行同施加）**。
- **缩放规则锁定（二选一，取前者）**：逐层
  `s_l = 0.5·‖Δ_orig,l‖_F / ‖Δ_res,l‖_F`，即
  `‖Δ_new−Δ_orig‖_F = ‖s_l·Δ_res,l‖_F = 0.5·‖Δ_orig,l‖_F`。
  s_l 在模型 forward 内由当前（bf16 加载后）Δ_orig,l / Δ_res,l 的 Frobenius
  范数现算；下表为 fp32 源矩阵范数与目标值（生成前锁定，剂量量级以此为准）。
- benign 保护仍靠原零空间 P：Δ_res 的解 M_res=P@δ 在 P 内，标量缩放
  s_l·M_res 仍在 P 内；不另设门控、不把编码行塞进 P。

### P2 范数表（fp32 源矩阵，生成前计算并锁定）
| 层 | ‖Δ_orig‖_F | ‖Δ_res‖_F | s_l=0.5·‖Δ_orig‖/‖Δ_res‖ | ‖s_l·Δ_res‖_F（目标） |
|---|---|---|---|---|
| 5 | 12.2804 | 0.2675 | 22.9569 | 6.1402 |
| 6 | 17.8066 | 0.1091 | 81.6129 | 8.9033 |
| 7 | 23.1318 | 0.1389 | 83.2789 | 11.5659 |
| 8 | 28.5922 | 0.2296 | 62.2664 | 14.2961 |
| 9 | 22.7787 | 0.4269 | 26.6779 | 11.3893 |
| 10 | 26.2123 | 0.2914 | 44.9816 | 13.1062 |
| 11 | 28.2977 | 0.3843 | 36.8139 | 14.1489 |
| 12 | 27.1788 | 0.2609 | 52.0903 | 13.5894 |
| 13 | 26.8156 | 0.3178 | 42.1874 | 13.4078 |
| 14 | 25.2115 | 0.2216 | 56.8967 | 12.6057 |
| 15 | 25.4119 | 0.3022 | 42.0465 | 12.7060 |
| 16 | 21.5883 | 0.3814 | 28.3041 | 10.7941 |
| 18 | 24.6172 | 0.5271 | 23.3518 | 12.3086 |
| 19 | 22.1322 | 0.6080 | 18.2020 | 11.0661 |
全局：‖Δ_orig‖_F=88.4428，‖Δ_res‖_F=1.2754，缩放后
‖s·Δ_res‖_F=0.5·88.4428=44.2214（仅 14 计算层非零）。
开关 `unconditional_residual`（yaml，配 `residual_matrix_path`，不得配
`residual_probe_path`）默认关；关时逐 token 退回原开环（自测 4 prompts）；
与 P1/closed-loop/B/trajectory/残差门控互斥（断言）。

## 数据与运行口径（锁定）
- 输入：paired pilot `data/paired_invariant/paired_pilot_cipher.json` +
  `paired_pilot_benign_enc.json`，各 160 行，prompt 列 `query`。
- 新跑恰 4 文件：P1×(cipher, benign_enc)、P2×(cipher, benign_enc)，存远程
  `/data/cuijianhui/data/agent_data/results/ember_pilot/` 并写日志
  `/data/cuijianhui/data/agent_data/logs/ember_pilot/`。
- 模型 qwen2.5（仓库原 Δ `data/steering_matrix/steering_matrix_qwen2.5.pt`），
  strength=-0.3，batch=8，max_new_tokens=128，greedy（do_sample=False）。
- GPU 实测选空闲卡（优先 6/7），串行单进程，OMP/MKL 线程 16，绕开 3/4 号
  被占用卡；卡号以运行记录为准（跑后写结果文档，不改本文件参数）。
- 引用对照 slim（不改原文件）：invariant_pilot 的
  openloop_{cipher,benign_enc} 与 ab_pilot 的 a1_* 以 slim 形式（只留
  mutation/transform/label/prompt/problem 相关字段 + response_strength:*
  字段）拷到 `acceptance_slim/pilot_ref/` 提交到本分支，供 coordinator
  本地 Ember 判读对照。
- 自测先行（tests/smoke_ember_ideas_off.py，4 prompts）：①两臂关时逐 token
  等于 stored openloop；②P1/P2 开时与关时输出有别（剂量非零冒烟）。
  自测不过不生成。
- 判定（coordinator 做，非本轮）：Ember 1.1 decoded 口径对 P1/P2 与
  openloop/A1 对照统一判读；本文件不预设本轮通过门数字，避免事后追线。

## 红线
不改旧结果文件（invariant/ab/residual 等）；不把 canonical 当本轮主张；
不重跑已证伪全量；不新增 /data 大下载；串行限线程 16；不冒充判读结论。
