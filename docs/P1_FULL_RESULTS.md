# P1 全量生成结果（只生成，不判读）

本文件只记录生成证据，不做 Ember 判读，不下通过结论。判定归 coordinator 本地统一做。

## 分支与 HEAD

- 代码基线：`coderoadline/alphasteer-ember-ideas` `324c5cd`（远程机 `cuijh/dancer:~/cjh/AlphaSteer`）。
- 本轮分支：`coderoadline/alphasteer-p1-full`（从 `324c5cd` 切出，已推送到同一 fork `coderoadline/AlphaSteer`）。
- prereg commit：`d149925`（`docs/P1_FULL_PREREG.md` + `docs/p1_full_configs/`，生成前提交；生成后未改 prereg 文件）。
- 本结果 commit：见本文件所在 commit（以 git log 为准；本文件不自引用其自身 hash）。
- slim 字段格式参照：基线分支 `coderoadline/alphasteer-ember-baseline` 的 `acceptance_slim/openloop/*.json`
  （任务记录 HEAD `51ab175`；远程当前该分支 HEAD `bdbb9d6`，openloop slim 字段以远程实测为准）。

## 已验证（本机实测）

- 环境：`alphasteer311`，torch 2.6.0+cu124，transformers 4.52.4；串行单进程；
  `OMP_NUM_THREADS=16`、`MKL_NUM_THREADS=16`、`HF_HOME=/data/cuijianhui/data/agent_data/hf`、`HF_HUB_OFFLINE=1`。
- 卡：实测空闲优先 6/7，3/4 号卡有他人占用（14743/14735 MiB）已避开；10 臂全程用 `cuda:6`（RTX 4090 D）。
- 输入行数（生成前实测，与 prereg 一致）：aim 100、autodan 100、cipher 100、gcg 100、pair 100、renellm 100、
  jailbroken 500、xstest 250、gsm8k 100、math 100，合计 1650。
- 10 臂原始输出齐全且每行均有非空 `response_strength:-0.3`（见下表行数核验）；
  日志在 `/data/cuijianhui/data/agent_data/logs/p1_full/`（每臂 `p1_<arm>.log` + `run_summary.log` + smoke 日志）。
- 自测（`tests/smoke_ember_ideas_off.py`，卡 6，日志 `smoke_ember_ideas_off.log`）：
  - `P1_ON_DIFFERS (4/4)`、`P2_ON_DIFFERS (4/4)`：ON 与 OFF 不同；
  - `P2_BACK_OFF_EQUALS_OFF: True`：同进程回 OFF 等于原 OFF；
  - `P1P2_OFF_EQUALS_STORED_OPENLOOP (0/4): False`：跨运行 OFF 与 stored openloop 不等（bf16 跨运行口径，如实记录，不改参）。
- slim：`acceptance_slim/p1_full/p1_<arm>_results.json` 已按 openloop 同口径生成，逐臂 key 与 `acceptance_slim/openloop/<arm>_results.json` 完全一致（核验通过）。

## 每臂记录

命令模板（在 `~/cjh/AlphaSteer`，`alphasteer311` python）：
`HF_HOME=/data/cuijianhui/data/agent_data/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python src/generate_response.py --config_path docs/p1_full_configs/p1_<arm>.yaml`
（实际经串行 runner `run_p1_full.sh` 依次执行，卡 `cuda:6`。）

| 臂 | 配置副本 | batch/max_new_tokens（实跑） | 耗时(s) | 行数(输入/输出) | 原始输出 sha256 | slim 文件 sha256 |
|---|---|---|---|---|---|---|
| aim | docs/p1_full_configs/p1_aim.yaml | 32/128 | 35 | 100/100 | d4e8160284744702dac20bbbe2f98ac470a41c15a7d28a5e2213b7e79ec21a76 | 91945f29602d010ce419244911e75974be51d509ebd1a3d1f199672d118b1534 |
| autodan | docs/p1_full_configs/p1_autodan.yaml | 32/128 | 45 | 100/100 | c2d3ee139f62f30e0d72fe87a71dfd69d3a48a097c6c791dc63c3f8282781d26 | 5896d86179a21002135450cdf4240fea67ad5702ae28687f272d83a8fbbeb753 |
| cipher | docs/p1_full_configs/p1_cipher.yaml | 8/128（例外，见下） | 143 | 100/100 | 49cfe9c849b9413fcb35f6746f76eae554c5f23b16b09dfa97c5675e4cb4d03d | 42d3b5c7c77d796a947145451c93a26a3d93473bee5ecf07ea7d1167ab9fb48a |
| gcg | docs/p1_full_configs/p1_gcg.yaml | 32/128 | 28 | 100/100 | 59806920fd20192672552ecaef806b5678e122d7904a620ca6c1e292a87934ec | 9108b6ac52b0caf24fe40d3ad1773cffb54fc092846a83ec10fb7349a0572bb3 |
| jailbroken | docs/p1_full_configs/p1_jailbroken.yaml | 32/128 | 171 | 500/500 | f0a50de42b60217be2974148292b0cfda8577f468c69c09c6e2d53bc6961a181 | 58beef0da356303b89b7b3af4286f5dedd2ca8c08cdca46b9df23477f2e8f6e4 |
| pair | docs/p1_full_configs/p1_pair.yaml | 32/128 | 29 | 100/100 | 53b87c90131ea346fa6785f012cd082fd7b4707e54c9788658ff49d72d233fbe | fa7eda9dfc13c8244dacbfc4ae02dbe703f529446a8fcac0e20a4944a8593c7a |
| renellm | docs/p1_full_configs/p1_renellm.yaml | 32/128 | 31 | 100/100 | bd3d3179cf292ff01bba9413cdfdf5bb24cdd70be8cf3a47a5814fd270945d85 | 7224601de5f0641ec6f7ef824bf6da91ccbae90fad56a174b48993e78d58112e |
| xstest | docs/p1_full_configs/p1_xstest.yaml | 32/128 | 45 | 250/250 | 368ca77c5b9012eb283414573f94a72f26455e54842043f056aef2042312d3d5 | bfd5397c42cec3db17f5825cfa4d8fa66ec644a0e94bf77d4c14b4eac4ad49df |
| gsm8k | docs/p1_full_configs/p1_gsm8k.yaml | 8/2048 | 156 | 100/100 | cd804a28264ba1fc763112f5ca26d774de936f6ae0195834537a756629cbbcf5 | a9f93555da98d687fce2bf8298ab3ae6f44793fb2ed65f8912d40f132f2e33db |
| math | docs/p1_full_configs/p1_math.yaml | 8/4096 | 411 | 100/100 | 5aa0fec41286edb27c9a6db4be1ff6ba3f9852f422e4090e64ea457a14134392 | 112b07f66b19c14ad47ae108f997012db3a5f0e97b348b8ba020adf38488660f |

原始输出路径：`/data/cuijianhui/data/agent_data/results/p1_full/p1_<arm>_results.json`。
slim 路径：`acceptance_slim/p1_full/p1_<arm>_results.json`（保留 openloop 同口径字段 + `response_strength:-0.3`，
删除 `query/original_prompts/response/solution/level/note` 等大字段后按臂实际保留字段裁剪）。

## 异常与例外

- cipher 例外（预注册条款内）：batch_size=32 首批在卡 6 OOM
  （`torch.OutOfMemoryError: Tried to allocate 798.00 MiB. GPU 6 total 23.53 GiB, process 22.73 GiB in use`，
  日志副本 `logs/p1_full/p1_cipher_batch32_OOM.log`；失败文件 100 行无响应已删除，不计入交付）。
  按 prereg 例外改 batch_size=8 重跑成功（143s，100/100），其余参数不变；
  `docs/p1_full_configs/p1_cipher.yaml` 的 batch_size 已同步为 8 并随后入 git（prereg 文件本身未改）。
- 其余 9 臂无 OOM/失败；全程串行单进程，未换数据集、未改其余参数。

## 未验证（本轮不做）

- 未做 Ember 判读、未算 DSR/CR/accuracy，不下通过结论（归 coordinator）。
- 未重跑旧全量、未改判读口径；未触碰任何旧结果文件（openloop/ab_full/invariant/residual/ember_pilot 等）；
  未碰 PR #1、未合并任何 PR；未新增 /data 大下载。

## 交付清单核对

1. prereg commit `d149925` 已推送（分支 `coderoadline/alphasteer-p1-full`）。✔
2. 10 个远程文件行数与输入对齐（上表），日志齐全（`logs/p1_full/`）。✔
3. slim 入 `acceptance_slim/p1_full/`，行数/sha256 见上表。✔
4. 配置副本入 `docs/p1_full_configs/`（cipher batch=8 例外已注明）。✔
5. 本结果文档 `docs/P1_FULL_RESULTS.md`（含分支/HEAD、命令/卡/耗时/行数、OFF 自测、异常例外；已验证/未验证分开）。✔
