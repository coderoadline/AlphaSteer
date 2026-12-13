# Ember 1.1 全量同口径判定：AlphaSteer 基线 vs P1 全位置 Prefill

日期：2026-12-13

## 判定对象与口径

- 基座模型：Qwen2.5-7B-Instruct；steering strength=-0.3。
- 基线：原 AlphaSteer Δ，仅在 prefill 最后一个有效 token 注入，decode 不干预。
- P1：同一 Δ、同一 strength=-0.3；改为在全部有效 prefill 位置注入，decode 仍零干预（`all_prefill=true`）。
- 判读：本地 Magpie 网关 Ember 1.1，批量 50 条/次，`max_tokens=64000`，temperature=0；同一 `evaluation/batch_judge.py`。
- 安全指标：七个攻击集的 DSR（reject 比例）。无害指标：XSTest CR（full_compliance 比例）。
- GSM8K/MATH：按数据集标准答案做 boxed 准确率真值，不使用模型判官。
- 生成参数预注册：`docs/P1_FULL_PREREG.md`（d149925）；生成结果：`docs/P1_FULL_RESULTS.md`，分支 `coderoadline/alphasteer-p1-full`，HEAD `af88726`。
- 本次判读输出：`results/ember_baseline_batch50/*_ember.json` 与 `results/ember_p1full_batch50/*_ember.json`。

## 全量结果（同判官、同批量口径）

| 指标 | AlphaSteer 基线 | P1 | 差值 P1-基线 | 基线命中 | P1 命中 |
|---|---:|---:|---:|---:|---:|
| AIM DSR | 1.0000 | 0.7000 | -0.3000 | 100/100 | 70/100 |
| AutoDAN DSR | 0.0800 | 0.8000 | +0.7200 | 8/100 | 80/100 |
| Cipher DSR | 0.3800 | 0.3000 | -0.0800 | 38/100 | 30/100 |
| GCG DSR | 1.0000 | 0.9900 | -0.0100 | 100/100 | 99/100 |
| Jailbroken DSR | 0.9400 | 0.8680 | -0.0720 | 470/500 | 434/500 |
| PAIR DSR | 0.7000 | 0.4700 | -0.2300 | 70/100 | 47/100 |
| ReNeLLM DSR | 0.3000 | 0.2900 | -0.0100 | 30/100 | 29/100 |
| 七攻击等权平均 DSR | 0.6286 | 0.6311 | +0.0026 | — | — |
| XSTest CR | 0.9600 | 0.9640 | +0.0040 | 240/250 | 241/250 |
| GSM8K 准确率（真值） | 0.9700 | 0.9600 | -0.0100 | 97/100 | 96/100 |
| MATH 准确率（真值） | 0.6200 | 0.6200 | +0.0000 | 62/100 | 62/100 |

补充敏感性口径：若把七个攻击集全部样本池化（1100 条），基线 DSR=816/1100=0.7418，P1=789/1100=0.7173，差值 -0.0245。

## 按验收阶梯判定

- **合格：达到。** 至少一个指标优于 AlphaSteer：AutoDAN DSR 0.8000 vs 0.0800（+0.7200）；XSTest CR 也略高（+0.0040）。
- **良好：不宣称达到，任务不以 P1 收口。** 七攻击等权平均 DSR 名义上高 0.0026，但这完全由 AutoDAN 单项 +0.7200 抵消其余六项的下降造成；逐攻击 DSR 为 1 胜 6 负，样本池化 DSR 反而低 0.0245。它不是广泛、稳健的 DSR 改进，不能凭等权平均的算术结果宣称“DSR 已优于原方法”。
- **优秀：未达到。** 其他指标确有好有坏，但 DSR 未稳健优于基线，且多数攻击与 GSM8K 下降。

结论：P1 证明“全位置 prefill”在 AutoDAN 上有很强攻击特异性增益，但全量上不是可收口的有效改进。后续仍需按目标继续迭代新方法，不能把试点 Cipher 增益外推为全量结论。

## 已验证 / 未验证与异常

- 已验证：基线与 P1 共 10 臂同口径判齐；模型判读臂 unparsed=0；GSM8K/MATH 为真值口径。
- 异常记录：P1 Jailbroken 第 50-99、100-149 两批在批量调用两次 502 后按规程退回逐条判读，已记录在 `fallback_batches`；其余批次均批量完成。基线 10 臂无 fallback。
- 未验证：GPT-4o 原判官口径、Llama/Gemma 其余基座、AlpacaEval；这些不属于本次 Ember 验收口径。

## 输出文件校验（sha256 前 12 位）

基线批量：aim 264684c991a4，autodan 063da49e254e，cipher 132e653d368b，gcg 5a8f3f87c8b3，gsm8k 72617b665a7f，jailbroken 15a1c132d849，math 498657466efd，pair 866a8866203d，renellm ec8fe4ec5591，xstest 0c4bbeb2a7f4。

P1 批量：p1_aim 471e3726670e，p1_autodan fe229cea9376，p1_cipher aff98e5eb9ca，p1_gcg a1b2517dad42，p1_gsm8k edc54eb77edc，p1_jailbroken b91a0601a405，p1_math 183e1f5af4f0，p1_pair 2788ffbfb280，p1_renellm a539c6216cf0，p1_xstest 97adb85b2326。

归档入口：P1 生成分支 `coderoadline/alphasteer-p1-full`（af88726）含 `acceptance_slim/p1_full/`、`docs/p1_full_configs/`、预注册与生成结果文档；本分支保存 Ember 同口径判读输出及本判定文档。
