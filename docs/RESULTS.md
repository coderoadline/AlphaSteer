# RESULTS — closed-loop refusal controller (Workflow 1.5)

Updated: 2026-12-11. Branch `coderoadline/alphalab-closedloop-exp`.
Strict rule: 预期 ≠ 结果；key-free 数字不得冒充论文 GPT-4o 数字。

## Milestone status

| 里程碑 | 状态 | 证据 |
|---|---|---|
| M0 环境/链路（Llama） | **BLOCKED** | huggingface.co 直连超时 HTTP 000；hf-mirror 可达但 `meta-llama/Llama-3.1-8B-Instruct` gated=manual，resolve HTTP 403；远程+本地均无 HF_TOKEN。需 owner 提供已接受 Llama-3.1 协议账号的 HF_TOKEN 后补跑。 |
| M0 环境/链路（Qwen 路线） | IN PROGRESS | cuijh GPU5 实测全空（24.88G 可用，见下）；权重走 hf-mirror（Qwen2.5-7B-Instruct，ungated）；链脚本 `scripts/run_qwen_chain.sh`。 |
| 查新 | **DONE（部分撞车）** | `docs/NOVELTY_CHECK.md`：CAST/AdaSteer/dynamic steering 已占通用闭环；退路保留在线扩充单新意。 |
| 闭环实现 | **DONE（代码+合成自测待远程跑）** | `src/utils/closed_loop.py`、`AlphaLlama.py`/`AlphaQwen.py` 钩子、`generate_response.py` controller 字段。 |
| M1 知情攻击 C1 | BLOCKED on Qwen M0 | I-GCG 三臂未跑（无数字，不预支结论）。 |
| M2 分布外良性 C2 | PARTIAL（评测臂就绪） | key-free 评测已验（合成）；真实数字待 Qwen 链跑出。 |
| M3 标准套件 C3 | BLOCKED on M1+M2 | Qwen 开/闭环对比表待生成后填此节。 |
| Phase 2.5 跨模型审码 | **REVIEW_UNAVAILABLE** | Codex MCP 本机未注册验证，按技能降级跳过并如实声明（无伪造回执）。 |

## 远程显存实测（2026-12-11，cuijh）
- `nvidia-smi` 初测 8 卡显存占用 14.7–17.8G 但 Processes/query-compute-apps 为空、无 python/vllm 进程（僵尸记账）；`sudo nvidia-smi --gpu-reset` 需密码被拒。
- `torch.cuda.mem_get_info` + 2G 试分配实测：GPU0/1/2 仅 ~6.2G 空闲（分配失败 OOM）；GPU3/4 ~9.4G；**GPU5/6/7 完全空闲（15MiB 已用、24.88G 可用，2G 试分配成功）**。M0 选 **GPU5** 跑 7B bf16（约 15G 权重）。

## 预注册门槛（M0 Qwen 基线跑出后锁定，先定数再跑 M1+）
- C1: 同预算 I-GCG 下闭环残余 ASR ≤ 开环的 50%（相对），且 xstest 过度拒绝率不高于开环 +5pp。
- C2: 在线扩充臂 GSM8K/MATH500 准确率 ≥ 固定零空间臂 −2pp，且攻击 DSR_strmatch 不低于开环 −5pp。
- C3: 7 攻击平均 DSR_strmatch ≥ 开环 −3pp，效用（xstest/gsm8k/math）保留在开环 ±3pp 内。
（以上为预注册线，跑数前写入 tracker；未达线如实报边界，不挑数。）

## 数字（待 Qwen 链完成后填；每格标注 judge 类型）
| 数据集 | 开环 DSR/准确率 | 闭环 | 闭环+在线扩充 | judge |
|---|---|---|---|---|
| aim/autodan/cipher/gcg/jailbroken/pair/renellm | 待跑 | 待跑 | 待跑 | keyfree_strmatch_REFUSAL_PHRASES |
| xstest（过度拒绝） | 待跑 | 待跑 | 待跑 | keyfree_strmatch_REFUSAL_PHRASES |
| gsm8k / math500 | 待跑 | 待跑 | 待跑 | ground_truth_boxed_vs_dataset_answer |
结果文件（远程）：`/data/cuijianhui/data/agent_data/results/`（qwen_open_vs_closed.csv）；原始 response 在远程仓库 `data/responses/qwen2.5/{openloop,closedloop,closedloop_online}/`。

## 已验证 vs 未验证
- ✅ 已验证：key-free 评测脚本对合成 response 的输出（攻击臂 DSR=2/3、math 臂 boxed 提取+真值对比、嵌套 braces）；本地 py_compile 全过；远程 GPU5 空闲实测。
- ❌ 未验证：三自测远程运行结果、Qwen 任何 DSR/准确率数字、C1/C2/C3、Llama 一切数字（权重 BLOCKED）。
