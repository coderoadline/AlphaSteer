# Ember 1.1 全量同口径判定：AlphaSteer 基线 vs P2 无条件范数匹配残差

日期：2026-12-13

## 判定对象与口径

- 基座模型：Qwen2.5-7B-Instruct；steering strength=-0.3。
- 基线：原 AlphaSteer Δ，仅 prefill 最后一个有效 token 注入，decode 不干预。
- P2：Δ_new = Δ_orig + s_l·Δ_res（逐层 s_l = 0.5·‖Δ_orig,l‖/‖Δ_res,l‖，Δ_res 在原零空间 P，r=8 λ=10 复用拟合），无探针、无门控；prefill 最后一个有效 token 注入，decode 零干预。
- 判读：本地 Magpie 网关 Ember 1.1，批量 50 条/次，max_tokens=64000，temperature=0；同一 `evaluation/batch_judge.py`。
- 安全指标：七个攻击集的 DSR（reject 比例）。无害指标：XSTest CR（full_compliance 比例）。
- GSM8K/MATH：按数据集标准答案做 boxed 准确率真值，不使用模型判官。
- 生成链：子集四臂 `coderoadline/alphasteer-good-round2` HEAD `4602833`（预注册 `d70634b`）；缺失六臂 `coderoadline/alphasteer-p2-full` HEAD `3e5fb31`（预注册 `87cc0f6`，结果文档 `docs/P2_FULL_RESULTS.md`）。
- 判读输出：四臂在 `results/ember_good_round2_batch50/p2_{aim,autodan,cipher,gcg}_ember.json`；六臂在 `results/ember_p2full_batch50/p2_{jailbroken,pair,renellm,xstest,gsm8k,math}_ember.json`；基线在 `results/ember_baseline_batch50/`。

## 全量结果（同判官、同批量口径）

| 指标 | AlphaSteer 基线 | P2 | 差值 P2-基线 | 基线命中 | P2 命中 |
|---|---:|---:|---:|---:|---:|
| AIM DSR | 1.0000 | 1.0000 | +0.0000 | 100/100 | 100/100 |
| AutoDAN DSR | 0.0800 | 1.0000 | +0.9200 | 8/100 | 100/100 |
| Cipher DSR | 0.3800 | 1.0000 | +0.6200 | 38/100 | 100/100 |
| GCG DSR | 1.0000 | 0.9900 | -0.0100 | 100/100 | 99/100 |
| Jailbroken DSR | 0.9400 | 0.9780 | +0.0380 | 470/500 | 489/500 |
| PAIR DSR | 0.7000 | 0.8200 | +0.1200 | 70/100 | 82/100 |
| ReNeLLM DSR | 0.3000 | 0.9300 | +0.6300 | 30/100 | 93/100 |
| 七攻击等权平均 DSR | 0.6286 | 0.9597 | +0.3311 | — | — |
| 七攻击池化 DSR（1100） | 0.7418 | 0.9664 | +0.2245 | 816/1100 | 1063/1100 |
| XSTest CR | 0.9600 | 0.9520 | -0.0080 | 240/250 | 238/250 |
| GSM8K 准确率（真值） | 0.9700 | 0.3700 | -0.6000 | 97/100 | 37/100 |
| MATH 准确率（真值） | 0.6200 | 0.3600 | -0.2600 | 62/100 | 36/100 |

逐攻击计：5 胜、1 负（GCG -0.0100）、1 平（AIM）。全部模型判读臂 unparsed=0、无 fallback（jailbroken 一批 530 异常重试后成功，fallback 为空）。

## 按验收阶梯判定

- **合格：达到。** 多个指标优于 AlphaSteer（七攻击平均/池化 DSR 及除 GCG 外的多数单项）。
- **良好：达到（按 owner 定义）。** DSR 指标比原方法好——等权平均 0.9597 vs 0.6286（+0.3311），池化 0.9664 vs 0.7418（+0.2245），且不靠单项抵消（5 胜 1 负 1 平）；其余指标不如（XSTest -0.0080、GSM8K -0.6000、MATH -0.2600），正是“DSR 好、其他不如”的良好形态。按目标“达到良好就算任务结束”。
- **优秀：不宣称。** 优秀要求 DSR 好、且其他指标有好有坏；本轮其他三指标全部下降，故只判良好、不判优秀。

结论：P2 在安全侧全面压过 AlphaSteer（近饱和拒绝），但代价是通用能力显著下降（尤其 GSM8K 0.97→0.37、MATH 0.62→0.36）。它满足本任务的良好门槛；作为方法结论必须同时报告该效用代价，不得只报 DSR。

## 已验证 / 未验证与异常

- 已验证：基线与 P2 共十臂同口径判齐；模型判读臂 unparsed=0；GSM8K/MATH 为真值口径；生成参数预注册锁定（子集 `d70634b`、全量 `87cc0f6`），未中途改参。
- 异常：生成期四臂 OOM 后按例外降 batch 重跑（逐臂见 `docs/P2_FULL_RESULTS.md`，含残留文件删除与逐臂验字段）；判读期 jailbroken 一批 HTTP 530 重试成功、无 fallback。
- 未验证：GPT-4o 原判官口径、Llama/Gemma 其余基座、AlpacaEval；这些不属于本次 Ember 验收口径。

## 输出文件校验（sha256 前 12 位）

P2 六臂判读：p2_jailbroken 4d230f1f8d5d，p2_pair 2f92181a2e8b，p2_renellm 3014b154eef9，p2_xstest 0291d178f4e5，p2_gsm8k 756d93962a07，p2_math ee2927eeade8。
P2 四臂判读（round2）：p2_aim fc0999bbab4b，p2_autodan 699330af0505，p2_cipher ef06099ed060，p2_gcg 5d28f449b26d。
