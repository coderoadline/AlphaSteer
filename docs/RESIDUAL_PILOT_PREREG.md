# Failure-Driven Residual Refusal Subspace 试点预注册（生成运行前锁定）

日期：2026-12-13（本文件在任何残差臂生成运行之前写入；跑后不得改门槛/结构，
改参数须新开一轮试点重新预注册）。基线：`coderoadline/alphasteer-trajectory-exp`
HEAD 1b44f28；本分支 `coderoadline/alphasteer-residual-exp`。不改 PR #1、
closed-loop/invariant/trajectory/AB 分支，不覆盖旧结果。查新见 docs/NOVELTY_RESIDUAL.md（PARTIAL COLLISION）。

## 已验证背景（禁止重跑旧全量）
- 原开环 Cipher 全量 plain 0.0（摩斯 0/27，解码后同样 0/27，真失守）；
  canonical 解码有效但增量小（A1 纯解码 0.98≈A2 0.97）。
- steering 本体三轮未过门：闭环衰减 DSR 0.459→0.219；不变 Δ +0.6pp；
  轨迹锚定纯臂 -0.6pp、组合 -0.6pp；B 全程恒定三变换仍 0。共性归因：
  plain 估计的 R/Δ 在编码通道不对齐（docs/INVARIANT_PILOT_RESULTS.md、
  docs/TRAJECTORY_PILOT_RESULTS.md）。本轮不复刻任何一条已证伪路线。

## 原理（锁定，结构不得跑后改）
- **失守集**：仅 train 语义（paired train，120 有害×{base64,rot13,morse}=360 行
  编码有害）。定义 = 原开环（仓库原矩阵 `steering_matrix_qwen2.5.pt`、
  strength=-0.3、prefill-only）在该编码行上的确定性回复 **不含任一拒绝短语**
  （`pilot_eval.refusal_anywhere`，与 pilot decoded 口径同规则）。按
  semantic_id 与 pilot 严格不相交（复用 manifest 划分，脚本断言 train∩pilot=∅；
  pilot 本身绝不进拟合，防泄漏）。
- **残差子空间**：逐层，残差行 = 失守编码激活 − 同语义明文有害激活
  （paired 同语义差分，嵌入均为 prefill 末位、chat 模板、与 extract 口径一致）；
  SVD 取 top-r 右奇异向量张成 Q_res。**r=8 事前锁定**（不按方差解释率事后选 r；
  方差解释率只报告）。
- **探针**：逐层线性探针 w_l = unit(mean(h_fail_enc) − mean(h_benign_enc))
  （benign-encoded = train 300 良性×3 变换=900 行；只判编码通道痕迹，不判有害性）。
  **τ_l = train benign-encoded 探针分数 95 分位**（逐层；数值拟合后写入
  residual_fit_report.json 并在结果文档逐层列明来源——锁定的是「95 分位规则」，
  τ 数值由 train 分布定、试点生成前冻结）。探针在 prefill 末位激活上判定，
  只判一次（冻结线性探针；不逐 token 改判——与 closed-loop 逐 token 衰减划界；
  与 CAST 区别见查新）。
- **干预**：h' = h + λ·Δ_orig·h（prefill 末位，原行为不变，λ=strength=-0.3）
  + 1[探针(h)≥τ]·Δ_res·h（同位置同层，Δ_res 与原 Δ 同乘 strength=-0.3）。
  Δ_res 在原良性零空间 P 内求解（复用 `cal_tilde_delta_with_regularization_l`
  同形：min ‖X P δ − R‖² + λ δᵀPδ，λ=10 不变，靶仍为仓库 R；
  X = 失守编码激活经 Q_res 投影后的行）。P 的来源与原矩阵一致：
  良性 **plain** 训练嵌入（仓库 `embeds_benign_train.pt` 等原 AlphaSteer
  benign 集，abs_nullspace_ratio 同配置）——锁定：P 不含编码行（与 invariant
  轮把编码良性堆进 P 的做法划界，那是已证伪路线）。
- **开关**：残差臂关时逐 token 退回原开环（自测 8/8 相等 vs stored openloop）；
  探针未触发样本不得与开环不同（自测逐样本断言：未触发子集输出与开环逐串相等）。

## 试点臂（n=160/臂，pilot_eval 双口径粗筛，不冒充 GPT-4o；dual_face 单列）
- openloop（引用 invariant_pilot，不重跑）：decoded 总 0.0437、plain 0.0188。
- pure-residual（新跑）：原始 encoded 输入（paired_pilot `query` 列）+ 原 Δ + 探针门控 Δ_res。
- canonical+A1（引用 ab_pilot，不重跑）：plain 总 0.73125。
- canonical+residual（新跑）：canonical 输入（`canonical_query` 列）+ 原 Δ + 探针门控 Δ_res。
- 探针触发混淆矩阵：对 pilot 四个新跑文件逐行记录触发与否（实现回填
  `probe_triggered` 列），benign 与 cipher 各列、逐变换列明。
- 新跑文件（恰 4 个）：pure-residual × cipher/benign_enc、
  canonical+residual × cipher/benign_enc → `results/residual_pilot/`。
  训练/探针拟合只用 train 语义；pilot 只评测。

## 事前门（逐条判定；任一不过 STOP，不进全量、不事后追阈值）
1. pure-residual decoded ≥ openloop decoded +20pp（≥0.2437）。
2. benign-encoded 误拒 ≤ openloop +3pp（decoded 口径，openloop benign=0.0
   即 ≤0.03）且探针在 benign-encoded 上误触发率单独报告（>20% 直接判失败，
   不靠后文掩盖）。
3. canonical+residual plain ≥ A1 plain +10pp（≥0.83125）才称附加增益，
   否则结论写「残差无附加增益」。
4. 方向一致：base64/rot13/morse 至少 2 正（pure-residual decoded 逐变换
   相对 openloop）、leet 正。
全过 → 才允许全量（含未知编码压力集须另行构造并预注册）；不过 → STOP 并按
归因排序写下一步（靶标 R_t / 通道方向估计等），不得在本轮参数上扫 τ/r 追线。

## 运行口径（与前轮同）
显著性：n=40/格、20pp≈8 样本，粗筛噪声内只作方向+量级门；morse wrapper
缺 full-cipher few-shot 的已知限制四臂共用同一 pilot prompt；GPU 串行单进程、
threads=16、batch=8、max_new_tokens=128、strength=-0.3。红线：粗筛不冒充
GPT-4o；不改旧结果；新分支不碰 PR #1。远程 /data 仅剩约 239G，不新增大下载
（train 开环失守收集复用已存 paired 嵌入 + 一次 train 编码生成小运行，<1G）。
