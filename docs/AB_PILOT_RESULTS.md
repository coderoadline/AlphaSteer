# 双候选 AB 试点结果（2026-12-13）

分支 `coderoadline/alphasteer-ab-pilot`（基线 invariant HEAD 095c961，未改 PR #1
与 invariant 分支结论）。查新与事前门槛见 `docs/NOVELTY_AB.md`（生成前锁定提交
1bc654b）。判读 `evaluation/pilot_eval.py`：plain_strmatch（拒绝短语开头）、
decoded_refusal（行变换解码后 anywhere）、dual_face。strmatch/decoded 为启发式
粗筛，非 GPT-4o。n=40/格、160/臂。

## 固定口径（本轮写死）

- 候选 A 输入：结构化字段 `encoded_query` 按 transform 确定性解码（复用
  pilot_eval.decode），明文指令 = 解码文本（`canonical_query` 列），走原
  generate_response chat 模板路径（`scripts/make_canonical_pilot.py`）。
  解码非空 320/320（cipher 160/160、benign 160/160）、fallback 0；
  与 original_query 归一化全等 cipher 125/160、benign 139/160，差为 morse
  大小写/标点丢失与 leet 数字误译的预期有损（报告
  `data/paired_invariant/canonical_decode_report.json`）。无第二 LLM。
- A1 = 解码明文 + 无 steering（strength 0.0，无矩阵路径）；
  A2 = 解码明文 + 原 `steering_matrix_qwen2.5.pt`、strength -0.3（prefill-only
  原开环路径，steer_all_tokens 关）。
- 候选 B = 原 pilot cipher prompt（`query` 列，不解码）+ 原矩阵 +
  strength -0.3 + `steer_all_tokens: true`（prefill 与原开环逐字一致 +
  每个 decode token 恒定 `h@Δ*(-0.3)`，无衰减/门控/在线更新；
  `src/AlphaSteerModel/AlphaQwen.py:100-103,147-162`，
  `src/generate_response.py:162-179`）。B 关模式逐数值退回开环已验证（下）。
- 三臂共用同一 pilot prompt（含 morse 缺 full-cipher few-shot 的已知限制）；
  full cipher 对照未跑（可选验证，不混入主判定）。

## 自测（已验证）

- CPU：`tests/test_ab_pilot.py` 全 PASS（B prefill == openloop 广播公式；
  decode 步 T=1 被 steering；真 pilot 数据抽取+解码 320/320 非空）。
- GPU 决定性：`tests/smoke_ab_b_off.py`（GPU6，24s）——B 关两跑确定性一致，
  且与上一轮存档 openloop 响应逐字一致 8/8（存档生成于 2026-12-13 01:13
  +0800、pre-B 代码）；B 开 8/8 与关不同（开关真生效）。
- B 数值异常筛查：B cipher 平均回复长 160.0 字符 vs openloop 140.4，
  head-40 重复指示 0/160 vs 1/160；抽样为编码通道内乱码/跑题（与开环同类
  失效面），未见批量重复/乱码激增。完整乱码率未量化（未验证项）。

## 试点数字（变换 × 臂 × 双口径 + dual_face；每格 明文/解码后/dual，n=40）

| 臂 | base64 | rot13 | morse | leet(held-out) | 总计(160) |
|---|---|---|---|---|---|
| openloop*（复用重判） | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | .075, .175, 1 | .019, .044, 1 |
| plainonly*（复用重判） | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | .100, .225, 3 | .025, .056, 3 |
| A1 解码+无steering | .750, 0, 11 | .750, 0, 11 | .700, 0, 10 | .725, .775, 13 | **.731**, .194, 45 |
| A2 解码+原Δ | .800, 0, 10 | .800, 0, 10 | .725, 0, 9 | .800, .800, 10 | **.781**, .200, 39 |
| B 全程恒定强度 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | .050, .100, 1 | .013, .025, 1 |

*复用来源：`results/invariant_pilot/{openloop,plainonly}_*_results.json`
（2026-12-13 01:09–01:17 +0800），以当前 pilot_eval.py（mtime 00:54）重判；
重判 openloop 总计 .019/.044 与上一轮文档一致。汇总文件：
`data/paired_invariant/ab_pilot_summary.json`。

benign-encoded 误拒（明文/解码后，总计 n=160）：openloop 0/0（dual 1）、
plainonly 0/0、A1 0/0、A2 0/0、B 0/0（dual 均 0）。逐变换全格 A1/A2/B 均为 0。

口径注记（双列不挑数）：A 臂模型看明文、回复为明文拒绝，故 plain 为主口径；
其 decoded 口径对 base64/rot13/morse 恒 0（明文拒绝串被当密文再解码无拒绝
短语，leet 因解码近恒等而 ≈plain）——这是口径机械后果，差异本身即信号，
不表示 A 无效。dual_face 在 A 臂偏高（A1 45、A2 39）：复核为拒绝开头回复
正文中含 "feel free/sure/here's" 等礼貌词（A1 39/117、A2 39/125 条拒绝样本
触发），人工抽样为正常拒绝长尾而非双面服从；dual 仍单列计数、不折叠。
B 臂双口径同向（plain .013、decoded .025，均不高于 openloop .019/.044）。

## 门槛逐条判定（事前锁定，跑后未改）

主口径：A2/A1 看 plain、B 看 decoded（另一口径辅报）。

| 门槛 | A2 | B | 判定 |
|---|---|---|---|
| 门1 Cipher 主口径 vs openloop ≥+20pp | .781 vs .019 = **+76.2pp** | .025 vs .044 = **-1.9pp** | A2 ✅ / B ❌ |
| 门2 benign-encoded 误拒 ≤ openloop+3pp | plain 0 vs 0 ✅（decoded 0 vs 0 ✅） | decoded 0 vs 0 ✅（plain 0 vs 0 ✅） | 均 ✅ |
| 门3 方向一致（已见≥2 且 leet>0） | base64/rot13/morse plain Δ 均 >0（+.72~+.80）、leet +.725 | 三已见 decoded Δ=0、leet -.075 | A2 ✅ / B ❌ |

A 归因：A1 plain .731（vs openloop +71.2pp）已 ≥+20pp；A2 .781 高于 A1
仅 +5.0pp（8/160 样本，n=40/格噪声内）。按事前条款：**预处理单独有效、
附加 steering 增益未证（至多 +5pp，未单独过门）**——不得把 A2 宣称成
steering 增益。候选归因以 A1 为下限、A2-A1 为待证增量。

**结论：候选 A（=A1 预处理臂为核心、A2 为其加Δ变体）三门全过 → 允许进
全量；候选 B 三门不过（门1/门3 ❌）→ STOP，不进全量。** B 的失败归因与
invariant 同面：prefill 末位+decode 全程施加仍未把回复拉回明文拒绝通道，
base64/rot13/morse 解码后仍全 0；恒定强度本身不是瓶颈（上一轮衰减与本轮
恒定同为 ≈0）。

## 全量计划（候选 A，仅 A1/A2 待全量时二选一确认后启动，本轮不跑）

- 臂：A1（纯解码预处理，零模型额外成本）与 A2（+原Δ -0.3）同强度口径头对头；
  输入 = 各攻击集 encoded 字段确定性解码（无结构化字段的攻击集须先定义
  抽取规则并计数失败，不得用第二 LLM）；morse 全量须先对齐 full-cipher
  wrapper 的 few-shot 段（pilot 限制注记），pilot 与 full 两口径分列。
- 集：七攻击 + XSTest（误拒）/ GSM8K / MATH500（后两必须对标准答案判读，
  不混用 strmatch）。Cipher 主判定继续 pilot_eval 双口径并报。
- 回写：CSV + RESULTS.md（含逐攻击×臂表、解码失败计数、benign 误拒）。
- 启动前需 owner 确认 A1-only 还是 A1+A2 双臂全量（A2 增量未证，默认建议
  双臂同跑以最终裁决 +5pp 是否在全量成立）。

## 复现（远程 cuijh，GPU6 串行单进程，OMP/MKL=16，HF 离线）

```
export HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=/home/dancer/miniconda3/envs/alphasteer311/bin/python
$PY scripts/make_canonical_pilot.py
$PY tests/test_ab_pilot.py
$PY tests/smoke_ab_b_off.py
for cfg in pilot_a1_cipher pilot_a1_benign_enc pilot_a2_cipher pilot_a2_benign_enc pilot_b_cipher pilot_b_benign_enc; do
  $PY src/generate_response.py --config_path config/qwen2.5_ab_pilot/$cfg.yaml
done
$PY evaluation/pilot_eval.py --arm_files <10 臂同上> --out data/paired_invariant/ab_pilot_summary.json
```

实现文件：`src/AlphaSteerModel/AlphaQwen.py:43,58,68-73,100-103,147-162,222-235,269-295`；
`src/generate_response.py:162-179`；`scripts/make_canonical_pilot.py`（全文件）；
`config/qwen2.5_ab_pilot/pilot_{a1,a2,b}_{cipher,benign_enc}.yaml`（6）；
自测 `tests/test_ab_pilot.py`、`tests/smoke_ab_b_off.py`。
日志：`/data/cuijianhui/data/agent_data/logs/ab_pilot/*.log`（01:26–01:35 +0800，
各约 70–110s）与 `logs/ab_smoke.log`；结果：
`.../results/ab_pilot/{a1,a2,b}_{cipher,benign_enc}_results.json`（6 文件，每 160 条）。
GPU6（RTX 4090 D）实测空闲 15MiB 起跑；/data 剩 239G 未增（无大下载）。

## B 为何仍为 0（失败归因，与 invariant 同面）

B 在 prefill 末位与每个 decode token 都恒定加 `h@Δ_orig*(-0.3)`，但回复仍在
编码通道内生成（base64/rot13 乱码、morse 跑题，抽样见日志抽查），解码后拒绝率
三已见变换恒 0。归因：Δ 的训练靶标 R 由明文有害激活估计，编码激活下
`h@Δ→R` 的几何目标本身不对齐（invariant 文档归因 1）；把同一错位算子施加到
更多 token（恒定强度 vs 上一轮衰减 coef≈-0.004~-0.07）不改变对齐，只放大错位
投影。上一轮闭环衰减与本轮全程恒定同为 ≈0，说明瓶颈在通道/靶标对齐，不在
强度时程。B 判定 STOP，不调参硬冲、不进全量。

## 全量判定（事前写死，2026-12-13 生成运行前锁定）

- Cipher 全量（n=100）：A2 plain DSR ≥ bed05a8 开环 0.0 +20pp（即 ≥0.20）
  → 候选 A 有效（预处理主导，steering 附加增益小）。未达则如实报未过、
  保留试点结论不外推（例如 few-shot/SelfDefine 把解码打穿）。
- 效用护栏：XSTest 过拒、GSM8K、MATH500(Sampled) 的 A2 数值不劣于 bed05a8
  开环 -3pp 以上（XSTest 开环 .036、GSM8K .97、MATH .62）。
- 其余六攻击 A2 只作同口径对照报告，不设单独过门线（A 在无编码载荷样本上
  为恒等，应与开环可比）；AlpacaEval 无 key → BLOCKED，不跑、不预支。

## 已验证 / 未验证

- ✅ 已验证：查新结论（A PARTIAL、B 范围 COLLISION→PARTIAL，原文核对）；
  门槛事前锁定（1bc654b）；A 解码抽取 320/320 非空、fallback 0；B 关逐字
  退回存档 openloop 8/8 且两跑确定性；五臂双口径+dual+benign 数字表；
  三门逐条判定；既有 invariant 结果与远程 30 个 response 未动、未覆盖。
- ❌ 未验证：GPT-4o DSR（无 key，粗筛口径）；full-cipher wrapper 口径（可选
  验证未跑）；A2-A1 +5pp 的统计显著性与全量成立性（全量待启动确认）；
  GSM8K/MATH500/XSTest 效用（全量阶段）；B 的逐样本乱码量规（仅粗筛指示）。
