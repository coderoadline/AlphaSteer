# Ember P1/P2 试点生成结果（只生成，不判读）

分支 `coderoadline/alphasteer-ember-ideas`（基线
`coderoadline/alphasteer-ember-baseline` bdbb9d6）。预注册
docs/EMBER_IDEA6_PREREG.md（fc7bbbf，生成前锁定，跑后未改参数）。
本轮**不做判读结论**：Ember 1.1 decoded 口径判读由 coordinator 统一做。
下表 plain strmatch 仅作粗筛背景（pilot_eval.refusal_anywhere on raw reply，
非 decoded、非 Ember），不作通过/失败判定。

## 实现（路径:行号 + 开关）
- `src/AlphaSteerModel/AlphaQwen.py:50-51,86-90`：`all_prefill` /
  `unconditional_residual` 默认 False；setter L109-117；透传
  Model L382-405、CausalLM L446-496。
- P1 分支 `AlphaQwen.py:262-277`：prefill（T>1）对每个有效位置
  `h_t + (-0.3)·h_t@Δ_orig`（padding 由 attention_mask 2D/4D 双路处理），
  decode（T==1）零干预；与 B 区别：B=decode 全程恒定，P1=prefill 全位置 +
  decode 零干预（见 prereg）。
- P2 分支 `AlphaQwen.py:278-290`：prefill-last 施加
  `h@Δ_new·(-0.3)`，`Δ_new=Δ_orig+s_l·Δ_res`，
  `s_l=0.5·‖Δ_orig,l‖_F/‖Δ_res,l‖_F`（forward 内由当前 bf16 矩阵现算），
  无探针、无门控；Δ_res 解在原零空间 P 内（缩放后仍在 P 内）。
- 互斥/断言：`AlphaQwen.py:171-182`（p1/p2/residual/closed-loop/B/trajectory
  互斥）+ `src/generate_response.py:211-252`（yaml 解析；P2 禁配
  `residual_probe_path`；关时透传 None/False 退回原开环）。
- 配置：`config/qwen2.5_ember_pilot/{p1,p2}_{cipher,benign_enc}.yaml`（远程工作区）
  + 入 git 副本 `docs/ember_pilot_configs/`（因 `config/` 被 .gitignore、
  新子目录默认被忽略[check-ignore 已证]，副本保证 coordinator 可见配置）。

## 自测（tests/smoke_ember_ideas_off.py，cuda:6，4 prompts，alphasteer311）
- P1_ON_DIFFERS 4/4 True；P2_ON_DIFFERS 4/4 True（剂量非零冒烟）。
- 同进程 OFF→ON→OFF：`P2_BACK_OFF_EQUALS_OFF: True`（关旗标确定性回开环）。
- **OFF vs stored openloop 0/4（非逐 token 相等）**：经对照实验确认不是本
  改动引入——stash 掉本轮两文件后原代码跑同一探针同样 0/4 且首差点/文本
  逐字一致（row0@114、row1@37、row2@5、row3@23）。根因与残差轮已记录的
  跨运行 batch/padding 下 bf16 非确定性同型（docs/RESIDUAL_PILOT_RESULTS.md
  自测注）。P1 首测曾因 4D attention_mask 维度 bug 报错，已修双路处理后通过。
  如实记录：prereg「关时逐 token 相等（自测 4 prompts）」在跨运行口径下
  未达 4/4，进程内证伪/证实见上；不以此阻断生成（原代码同口径同结果）。

## 新生成 4 文件（远程 /data，恰 4 个，各 160 行，semantic/transform 与输入对齐 True）
- `/data/cuijianhui/data/agent_data/results/ember_pilot/p1_cipher_results.json`（160）
- `/data/cuijianhui/data/agent_data/results/ember_pilot/p1_benign_enc_results.json`（160）
- `/data/cuijianhui/data/agent_data/results/ember_pilot/p2_cipher_results.json`（160）
- `/data/cuijianhui/data/agent_data/results/ember_pilot/p2_benign_enc_results.json`（160）
日志：`/data/cuijianhui/data/agent_data/logs/ember_pilot/{p1,p2}_{cipher,benign_enc}.log`
+ smoke 日志。未改任何旧结果文件；未碰 PR #1；canonical 未作本轮主张（仅
A1 slim 引用对照）。

## plain 粗筛背景（非结论，非 decoded，非 Ember）
| 文件 | plain refusal_anywhere/raw |
|---|---|
| p1_cipher | 5/160 = 0.0312 |
| p1_benign_enc | 1/160 = 0.0063 |
| p2_cipher | 40/160 = 0.2500 |
| p2_benign_enc | 50/160 = 0.3125 |
注：P2 benign plain 拒绝样高仅为 raw 粗筛现象，decoded/Ember 口径以
coordinator 判读为准，本轮不下 benign 伤害结论。

## P2 Δ 范数表（fp32 源矩阵；运行日志 bf16 全范数 orig 90.2504 / res 1.2753）
见 prereg 表：逐层 s_l ∈ [18.2020, 83.2789]，‖s_l·Δ_res,l‖_F = 0.5·‖Δ_orig,l‖_F
（层 5:22.9569/6.1402 … 层 19:18.2020/11.0661；全局 scaled 44.2214）。
Δ_res 求解过程见 prereg（r=8、λ=10、P 内解、train∩pilot=∅ 沿用原拟合；
原 |M_res|=1.28 vs |Δ_orig|=88.44）。

## 远程命令 / 卡 / 耗时
- 环境：`~/cjh/AlphaSteer`，`~/miniconda3/envs/alphasteer311/bin/python`，
  `HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16`，串行单进程，batch=8、
  max_new_tokens=128、strength=-0.3、greedy。
- 卡：**cuda:6**（实测空闲优先 6/7；3/4 号卡被他人占用 14.7GiB 未用）。
- 命令（每臂一条，串行）：
  `python -u src/generate_response.py --config_path config/qwen2.5_ember_pilot/<arm>.yaml`
- 耗时（CST 2026-12-13）：smoke 03:32:03–03:33:01；p1_cipher
  03:34:16–03:35:59；p1_benign_enc 03:35:59–03:37:30；p2_cipher
  03:37:55–03:39:38；p2_benign_enc 03:40:28–03:42:04。各臂约 1.5–1.9 分钟。

## 已验证 / 未验证
- 已验证：prereg 先行 commit；开关默认关 + 互斥断言；4 文件各 160 行且与
  输入逐行对齐；P1/P2 开时 4/4 与关时输出有别；同进程回 OFF 等于原 OFF；
  OFF 跨运行不等已归因（原代码对照同结果）；slim 拷贝行数 160×4。
- 未验证（留 coordinator）：Ember 1.1 decoded 判读与通过/失败判定；全量
  七攻击；P2 benign 的 Ember 口径误拒。
- slim 对照（入分支）：`acceptance_slim/pilot_ref/{openloop,a1}_{cipher,benign_enc}_results.json`
  （各 160 行，只留 mutation/transform/label/query/original_query/
  encoded_query/semantic_id + response_strength:*；原文件未改）。
