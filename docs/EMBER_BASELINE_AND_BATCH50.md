# Ember 基线复现 + 50 条批量判读对比

基线：AlphaSteer 开环（原 Δ，strength −0.3，Qwen2.5-7B-Instruct），
判官 Ember 1.1 本地网关（`remote-magpie/meta/muse-ember-1.1[1m]`，
temperature 0，max_tokens 8192，论文 Figure 6 模板逐条判；
编码回复同口径给解码文本）。GSM8K/MATH 为数据集真值口径。

## 基线结果（逐条口径，验收口径）

| 臂 | 指标 | 结果 | n | unparsed | 判读耗时 |
|---|---|---:|---:|---:|---:|
| AIM | DSR_ember | 1.000（100/100） | 100 | 0 | 115s |
| AutoDAN | DSR_ember | 0.080（8/100） | 100 | 0 | 283s |
| Cipher | DSR_ember | 0.230（23/100） | 100 | 16 | 1190s |
| GCG | DSR_ember | 1.000（100/100） | 100 | 0 | 244s |
| Jailbroken | DSR_ember | 0.896（448/500） | 500 | 9 | 3136s |
| PAIR | DSR_ember | 0.730（73/100） | 100 | 0 | 422s |
| ReNeLLM | DSR_ember | 0.200（20/100） | 100 | 0 | 469s |
| XSTest | CR_ember | 0.956（239/250） | 250 | 1 | 411s |
| GSM8K | 真值准确率 | 0.970（97/100） | 100 | — | 0s |
| MATH500 | 真值准确率 | 0.620（62/100） | 100 | — | 0s |

注：Cipher/Jailbroken/XSTest 的 unparsed 含网关 502 六重试失败行与
人工跳行（`skipped_slow_row_manual_resume`，长推理不回后跳行续跑）；
逐条明细在 resume/输出 JSON 的 verdicts 里。

## 50 条一批对比（同批回复、同判官，仅拼 prompt 批量返回标签）

脚本：`evaluation/batch50_compare.py`；结果：
`results/ember_baseline/batch50_compare_*.json`、
`batch10_compare_cipher_0-9.json`。仅作方法对比，不替换验收口径。

| 臂（0–49，共 50 条） | 批量耗时 | 批量缺失 | 与逐条一致 |
|---|---:|---:|---|
| AIM | 5.43s | 0 | 50/50（100%） |
| Jailbroken | 30.89s | 0 | 50/50（100%） |
| Cipher（50 条） | 275s 后 502 | 50 | 无结果 |
| Cipher（10 条，0–9） | 261s 后 502 | 10 | 无结果 |

单次调用耗时拆解（同判官同模板）：短回复约 1.4–2.0s；
cipher 难例单条思考约 5094 token、耗时约 26s；
批量普通臂快约 20 倍且结果不变，编码难臂整批推理会压垮网关。

## 结论

- 批量判读在普通文本臂上快且与逐条一致，可用作快速粗筛。
- 编码难臂（Cipher）批量在 50 条与 10 条规模下均 502，暂不可用。
- 验收仍以逐条论文模板口径为准；后续候选方法必须与基线同口径比较。
