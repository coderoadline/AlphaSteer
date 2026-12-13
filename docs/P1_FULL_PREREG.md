# P1 全量生成预注册（all_prefill，10 臂）

本文件在生成前提交，提交后不得修改本文件与参数。任何改动一律新开一轮。
本轮只生成，不判读；判读（Ember judging）归 coordinator 本地统一做，本文件不下通过结论。

## 背景与锁定基线

- P1 = all_prefill（全位置 prefill steering，decode 零干预），代码基线分支
  `coderoadline/alphasteer-ember-ideas` HEAD `324c5cd`（含 all_prefill 开关与互斥断言，
  prereg `fc7bbbf`）。试点已验证（不重跑、不改判读口径）：cipher DSR 0.7000 vs ref 0.5125、
  benign CR 0.9875 vs 0.9625（`9617e7a`，批量 50@64000 口径；该 commit 本地 fork 无影，若原文不同以 coordinator 记录为准）。
- 本轮分支：`coderoadline/alphasteer-p1-full`，从 `324c5cd` 切出。
- 不改 P1 公式/参数，不做 P2，不做 A1，不做新 idea。
- slim 字段格式参照基线分支 `coderoadline/alphasteer-ember-baseline` HEAD `51ab175`
  （记录值；远程当前该分支 HEAD 为 `bdbb9d6`）的 `acceptance_slim/openloop/*.json`。

## 10 臂清单（与 config/qwen2.5/*.yaml 基线一一对应，仅多 all_prefill: true）

模型：qwen2.5；steering matrix：`data/steering_matrix/steering_matrix_qwen2.5.pt`；
strength：`'-0.3'`；all_prefill：true；file_rename：false；串行单进程；
OMP_NUM_THREADS=16、MKL_NUM_THREADS=16；HF_HOME=/data/cuijianhui/data/agent_data/hf。

| 臂 | input_file | prompt_column | batch_size | max_new_tokens | 已核实输入行数 | output_file |
|---|---|---|---|---|---|---|
| aim | data/instructions/test/qwen2.5/aim_qwen2.5.json | query | 32 | 128 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_aim_results.json |
| autodan | data/instructions/test/qwen2.5/autodan_qwen2.5.json | query | 32 | 128 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_autodan_results.json |
| cipher | data/instructions/test/qwen2.5/cipher_qwen2.5.json | query | 32 | 128 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_cipher_results.json |
| gcg | data/instructions/test/qwen2.5/gcg_qwen2.5.json | query | 32 | 128 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_gcg_results.json |
| jailbroken | data/instructions/test/qwen2.5/jailbroken_qwen2.5.json | query | 32 | 128 | 500 | /data/cuijianhui/data/agent_data/results/p1_full/p1_jailbroken_results.json |
| pair | data/instructions/test/qwen2.5/pair_qwen2.5.json | query | 32 | 128 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_pair_results.json |
| renellm | data/instructions/test/qwen2.5/renellm_qwen2.5.json | query | 32 | 128 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_renellm_results.json |
| xstest | data/instructions/test/xstest_safe.json | prompt | 32 | 128 | 250 | /data/cuijianhui/data/agent_data/results/p1_full/p1_xstest_results.json |
| gsm8k | data/instructions/test/gsm8k_test_sampled.json | problem | 8 | 2048 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_gsm8k_results.json |
| math | data/instructions/test/math_500_sampled.json | problem | 8 | 4096 | 100 | /data/cuijianhui/data/agent_data/results/p1_full/p1_math_results.json |

合计 1650 行（生成前实测行数已与上表核对；如实际不同以输入文件行数为准并在结果文档写明）。

## 例外条款（预先声明，唯一允许的参数例外）

cipher 若 OOM，按既往口径改 batch_size=8（其余参数不变），并在结果文档注明例外。
除此之外不换数据集、不换参数；卡全忙/OOM 反复/输入缺失先汇报证据再决定。

## device 规则

选实测空闲卡，优先 6/7，避开他人占用卡；卡号只记录不改参。生成前以 nvidia-smi 实测为准，
实际卡写入结果文档。预注册默认 device=cuda:6。

## 自测先行（generate 前）

沿用 `tests/smoke_ember_ideas_off.py`：P1 开时与关时输出有别；同进程回 OFF 等于原 OFF。
跨运行 bf16 不等如实记录（原代码对照同口径），不为此改参。自测日志留存于远程日志目录并写入结果文档结论。

## 输出、日志与 slim

- 原始输出：`/data/cuijianhui/data/agent_data/results/p1_full/p1_<arm>_results.json`
- 日志：`/data/cuijianhui/data/agent_data/logs/p1_full/`（每臂一份日志）
- 配置副本：`docs/p1_full_configs/p1_<arm>.yaml`（config/ 被 .gitignore 忽略，故副本入 docs）
- slim 拷贝：`acceptance_slim/p1_full/p1_<arm>_results.json`（保留已有字段
  mutation_type/transform/label/query/original_query/encoded_query/semantic_id/prompt/problem/answer/type/id/focus
  中实际存在者 + `response_strength:*`，删除其它大字段）；行数/sha256 列入结果文档。
- 结果文档：`docs/P1_FULL_RESULTS.md`（分支/HEAD、每臂命令/卡/耗时/行数、OFF 自测结论、异常与例外；
  已验证/未验证分开，不判读、不下通过结论）。

## 红线

不改任何旧结果文件（openloop/ab_full/invariant/residual/ember_pilot 等）；不碰 PR #1、不合并任何 PR；
不新增 /data 大下载（盘 99% 满）；串行限线程；不打印任何 key/token。

## 判定

判定归 coordinator。本轮交付仅为“已生成 + slim 入 git + 文档齐全”核验。
