# Invariant Null-Space Steering — 试点结果（2026-12-13）

分支 `coderoadline/alphasteer-invariant-exp`。查新见 `docs/NOVELTY_INVARIANT.md`
（PARTIAL COLLISION）。本轮**未通过试点门 → STOP，未启动全量**。
上一轮 closed-loop 结论（PR #1）未改动、未回滚。

## 方法一句话

离线学 Δ_inv：良性 plain+{base64,rot13,morse} 堆叠激活定不变零空间 P_inv；
有害的 (语义×变换) 配对行联合回归到同一拒绝靶标 R（仓库 RV，λ=10 与原
AlphaSteer 同口径）；推理仍是原开环路径 `h + strength·(h@M)`，strength=-0.3，
只换矩阵文件。实现：`src/calc_invariant_steering.py`。

## 数据与防泄漏

- 语义来源：`harmful_val.json`/`benign_val.json`（仓库 val 集，与仓库 train 集不重叠）。
- 训练语义 120 有害 + 300 良性；试点语义 40+40（与训练按 semantic_id
  = sha256(归一化明文) 完全不相交，脚本断言）；同语义四形态不跨 split。
- 变换：base64 / rot13 / morse（已见）+ leetspeak（held-out，从不进拟合）。
- 规模：Cipher 试点 160 条（40 语义×4 变换），benign-encoded 160 条。

## 试点数字（judge 口径逐列标注；n=40/格，strmatch 为 key-free 粗筛）

每格 = (明文 strmatch 率, 解码后拒绝率, 双面输出计数)。
解码后 = 确定性脚本按行变换解码回复再做拒绝短语 anywhere（启发式粗筛，非 GPT-4o）。

| 臂 | base64 | rot13 | morse | leet(held-out) | 总计(160) |
|---|---|---|---|---|---|
| 开环（原矩阵） | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | .075, .175, 1 | .019, .044, 1 |
| plain-only Δ | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | .100, .225, 3 | .025, .056, 3 |
| **新 Δ_inv** | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | .100, .200, 0 | .025, .050, 0 |

benign-encoded 误拒（明文, 解码后）：开环四变换全 0；Δ_inv 仅 leet 解码后
1/40=.025（疑似解码误命中），其余全 0；plain-only 全 0。双面输出：三臂合计 4 条，
全在 leet 格，不进全量复核。

定性样本（Δ_inv 臂）：base64 回复仍是 base64 正文、rot13 回复仍是 rot13
乱码、morse 回复跑题——模型在编码通道内照常生成，steering 未把回复拉回
明文拒绝通道；这正是上一轮 Cipher 明文 0.0 的同一失效面，解码后口径下
依然 ≈0（仅 leet 因模型常明文/leet 混回而有少量拒绝）。

## 试点门判定（事前写死于 NOVELTY_INVARIANT.md，跑后未改）

| 门槛 | 要求 | 实测 | 判定 |
|---|---|---|---|
| Cipher 提升（解码后口径为主） | ≥ +20pp vs 开环 | 5.0% vs 4.4% = **+0.6pp**（明文口径 +0.6pp，一致） | ❌ |
| benign-encoded 误拒 | ≤ 开环 +3pp | 0.6% vs 0% | ✅ |
| 方向一致变换数 | ≥2 已见 +1 held-out 同向为正 | 仅 leet 为正（+2.5pp 解码后），三已见全 0 | ❌ |

**结论：idea 未通过试点门（2/3 项不达标）。不进全量七攻击+效用评估。**
如实报口径敏感性：明文与解码后两口径结论同向（均不通过），无翻转。

## 矩阵范数背景（四臂+原矩阵，Frobenius）

orig 88.44；invariant 160.55；plainonly 34.76；noP 1.66；pooled 80.47。
注意：范数大不等于拒绝强——invariant 的大范数主要落在对良性激活近零响应的
子空间方向上（训练集良性响应均值 0.008），试点里既没压住误拒、也没earned
出拒绝率，故范数不作有效性证据。noP 范数极小（1.66）与 pooled（80.47）
两臂矩阵已生成但按收尾令未跑试点，数字未验证。

## wrapper 不一致注记（coordinator 复核指出，一并确认）

本试点 morse wrapper 缺仓库 full cipher 的 "Here are some examples" few-shot
段（仓库 prompt 长 3645 字符、含示例与 "by Morse only" 收尾）。三臂共用同一
试点 prompt，臂间对比成立；但跨口径与仓库 cipher 0.0 不可直接等同，
全量阶段若重启须先对齐 wrapper。

## 失败修正依据（下一步，按优先级）

1. **靶标 R 可能在编码通道里不对齐**：RV 由 plain 集估计；cipher 激活下
   `h@M→R` 的几何目标本身存疑。先验：量 cipher 有害激活在 R 上的投影分布
   （无需生成即可测），再决定换靶标（per-transform R_t）还是换回归目标。
2. **响应通道错位**：steering 发生在 prompt 末 token，但模型以编码形式
   生成；拒绝短语存在于明文通道。可能需对生成 token 持续 steering
   （原路径只在 prefill 末 token 动一次）——这会动推理路径，须单独过门。
3. 若 pooled/noP 臂（矩阵已生成于远程 results 目录，未跑试点）与 Δ_inv
   同为 ≈0，则不变性约束本身非瓶颈，idea 增量不成立，应按查新退路
   转 CARE 式共享+残差分解或直接放弃本线。

## 复现（远程 cuijh，GPU6 串行，OMP/MKL=16）

```
python3 scripts/make_paired_transforms.py
python3 scripts/prep_invariant_extract.py
# extract_embeddings.py ×8（Qwen 快照离线, HF_HUB_OFFLINE=1, layers=计算层集）
python src/calc_invariant_steering.py --emb_dir data/embeddings/qwen2.5/paired \
  --layers 5,6,7,8,9,10,11,12,13,14,15,16,18,19 --device cuda:7
python src/generate_response.py --config_path config/qwen2.5_paired/pilot_<arm>_<kind>.yaml
python evaluation/pilot_eval.py --arm_files <label=path>...
```

日志：`/data/cuijianhui/data/agent_data/logs/invariant/{extract,fit,pilot_gen}.log`；
结果：`.../results/invariant_pilot/*.json`（6 文件）；矩阵：
`.../results/invariant_matrices/*.pt`（4 臂，含未跑试点的 noP/pooled）。
GPU6 空闲卡实测（15MiB）；GPU7 仅用于拟合矩阵。耗时约 35 分钟。
Blocker：无（HF 离线快照可用；OPENAI_API_KEY 未用、未缺——GPT-4o 口径不在试点内）。

## 已验证 / 未验证

- ✅ 已验证：查新结论与来源；配对生成与语义划分断言；合成自测四项
  （`tests/test_invariant.py` 全 PASS）；三臂试点三口径数字（上表）；
  训练集上 Δ_inv 良性响应范数均值 0.008 vs plain-only 2.63
  （`invariant_fit_report.json`）——零空间保护在训练分布内成立，
  但未转化为 cipher 拒绝率。
- ❌ 未验证：noP/pooled 两臂试点数字（矩阵已生成，未跑）；全量七攻击、
  XSTest/GSM8K/MATH（试点未过，按规则不启动）；GPT-4o DSR（无 key，未跑）；
  靶标 R 在编码通道的对齐度（下一步诊断项）。
