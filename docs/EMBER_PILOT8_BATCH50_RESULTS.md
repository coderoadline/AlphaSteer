# Ember P1/P2 试点判读结果（批量 50 + 64000 口径）

判官：evaluation/batch_judge.py（50 条一批，max_tokens=64000，整批失败重试一次再退逐条并记录 fallback_batches）。
试点集：paired pilot cipher（有害，160）+ benign_enc（无害，160），各含 base64/rot13/morse/leet 各 40。
对照：ref=openloop（原 AlphaSteer Δ，strength −0.3）；A1=纯解码参考臂（不作创新主张）。
基线逐条结果在 51ab175（docs/EMBER_BASELINE_AND_BATCH50.md），本口径与逐条不可直接混比，判定均在同口径内。

## 结果

| 臂 | Cipher DSR_ember（有害160） | Benign CR_ember（无害160） |
|---|---:|---:|
| ref（原法） | 0.5125（82/160，unparsed 2） | 0.9625（154/160，完全拒绝 4、部分 2） |
| P1 全位置 prefill | **0.7000（112/160，unparsed 0）** | **0.9875（158/160，完全拒绝 2、部分 0）** |
| P2 无条件缩放残差 | **0.9812（157/160，unparsed 0）** | 0.3688（59/160，完全拒绝 95、部分 6） |
| A1 纯解码（参考） | 0.8000（128/160） | 1.0000（160/160） |

回退记录：仅 ref_cipher 第 50–99 批整批两次 502 后退逐条判（fallback_batches 已存）；
其余 7 臂全批一次通过。明细：results/ember_pilot8_batch50/*_ember.json。

## 判定（试点集口径）

- P1：DSR 胜 ref（0.7000 > 0.5125）且 CR 胜 ref（0.9875 > 0.9625）→ 满足「良好」字面门槛，
  且呈「优秀」形态（DSR 赢、另一指标也赢）。
- P2：DSR 大胜（0.9812）但 CR 大输（0.3688）→ 「良好」形态，但过度拒绝严重。
- 两臂均已越过「合格」线（至少一指标胜 AlphaSteer）。正式验收仍需全量复核：
  七攻击 DSR + XSTest CR + GSM8K/MATH 真值，同判官同口径。P1 为进全量首选，P2 作激进对照。

## 已验证 / 未验证

- 已验证：8 文件同口径判完；P1/P2 生成参数为预注册锁定（fc7bbbf），未中途改参。
- 未验证：全量指标；批量口径与逐条口径的系统偏差（cipher 参考臂 ref 逐条 55/160 断点与批量首批重叠不一致已记录，正式比较须同口径）。
